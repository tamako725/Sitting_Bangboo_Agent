"""Windows microphone client; all VAD, ASR and decisions run in Agent."""
from __future__ import annotations
import faulthandler, json, queue, sys, threading, time, traceback, webbrowser
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk
import cv2
import numpy as np
import sounddevice as sd
import websocket

ROOT=Path(__file__).resolve().parent; CONFIG=ROOT/"client_config.json"; RATE=16000
CRASH_LOG=ROOT/"client_crash.log"
_crash_stream=None

def _record_crash(kind, exc_type, exc_value, exc_traceback):
 try:
  with CRASH_LOG.open("a",encoding="utf-8") as out:
   out.write(time.strftime("\n%Y-%m-%d %H:%M:%S ")+kind+"\n")
   traceback.print_exception(exc_type,exc_value,exc_traceback,file=out)
 except Exception: pass

def _install_crash_logging():
 global _crash_stream
 _crash_stream=CRASH_LOG.open("a",encoding="utf-8")
 faulthandler.enable(_crash_stream,all_threads=True)
 sys.excepthook=lambda t,v,tb:_record_crash(" main-thread",t,v,tb)
 def thread_hook(args):
  _record_crash(f" background-thread {args.thread.name}",args.exc_type,args.exc_value,args.exc_traceback)
 threading.excepthook=thread_hook
class BombuClient:
 def __init__(self,root):
  self.root=root; root.title("邦布 Windows 采集端"); root.geometry("1180x900")
  self.expected_character=self._character_choice()
  self.events=queue.Queue(); self.audio=queue.Queue(maxsize=16); self.video=queue.Queue(maxsize=2); self.stop_event=threading.Event(); self.ws=None; self.vision_ws=None; self.stream=None; self.camera=None; self.running=False; self.last_vision_log=""; self.last_vision_log_at=0.0
  self.character_mismatch_logged=False
  self.compare_mode=False
  self._ui(); root.after(50,self._drain); root.protocol("WM_DELETE_WINDOW",self.close)
 def _character_choice(self):
  try: data=json.loads(CONFIG.read_text(encoding="utf-8"))
  except Exception: data={}
  current=str(data.get("character_id") or "")
  if current in ("eous","06","18"): return current
  dialog=tk.Toplevel(self.root); dialog.title("首次启动：选择人格"); dialog.resizable(False,False); dialog.transient(self.root); dialog.grab_set()
  ttk.Label(dialog,text="选择这台邦布固定使用的人格（更改后需重启云端服务）",padding=14).pack()
  value=tk.StringVar(value="eous"); names={"01／伊埃斯":"eous","06号":"06","18号":"18"}
  box=ttk.Combobox(dialog,state="readonly",values=list(names),width=24); box.current(0); box.pack(padx=14,pady=4)
  def save():
   value.set(names[box.get()]); dialog.destroy()
  ttk.Button(dialog,text="确认",command=save).pack(pady=14); dialog.protocol("WM_DELETE_WINDOW",save)
  self.root.wait_window(dialog); data["character_id"]=value.get()
  CONFIG.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
  return value.get()
 def _ui(self):
  f=ttk.Frame(self.root,padding=18); f.pack(fill="both",expand=True)
  ttk.Label(f,text="邦布 Windows 采集端",font=("Microsoft YaHei UI",20,"bold")).pack(anchor="w")
  ttk.Label(f,text="本机只采集摄像头和麦克风；视觉、VAD、ASR、Qwen 与动作决策均在云机运行。").pack(anchor="w",pady=(4,14))
  self.character=tk.StringVar(value=f"期望人格：{self.expected_character} ｜ 云端实际人格：等待连接")
  ttk.Label(f,textvariable=self.character,font=("Microsoft YaHei UI",11,"bold")).pack(anchor="w",pady=(0,8))
  row=ttk.Frame(f); row.pack(fill="x"); self.button=ttk.Button(row,text="启动摄像头/麦克风",command=self.toggle); self.button.pack(side="left"); ttk.Button(row,text="打开网页测试面板",command=self.open_web).pack(side="left",padx=10)
  self.connection=tk.StringVar(value="尚未启动"); ttk.Label(f,textvariable=self.connection).pack(anchor="w",pady=10)
  meter=ttk.LabelFrame(f,text="云端音频状态",padding=12); meter.pack(fill="x")
  self.rms=tk.DoubleVar(); self.vad=tk.DoubleVar(); ttk.Label(meter,text="RMS").grid(row=0,column=0,sticky="w"); ttk.Progressbar(meter,variable=self.rms,maximum=.04).grid(row=1,column=0,sticky="ew",padx=(0,12)); ttk.Label(meter,text="Silero VAD").grid(row=0,column=1,sticky="w"); ttk.Progressbar(meter,variable=self.vad,maximum=1).grid(row=1,column=1,sticky="ew"); meter.columnconfigure((0,1),weight=1)
  self.guide=tk.StringVar(value="建立 SSH 隧道后启动麦克风。"); ttk.Label(f,textvariable=self.guide,wraplength=730).pack(fill="x",pady=12)
  self.subtitle=tk.StringVar(value="等待说话……"); ttk.Label(f,text="ASR 字幕",font=("Microsoft YaHei UI",12,"bold")).pack(anchor="w"); ttk.Label(f,textvariable=self.subtitle,wraplength=810,font=("Microsoft YaHei UI",17)).pack(fill="x",pady=8)
  vision_box=ttk.LabelFrame(f,text="云端视觉判定",padding=10); vision_box.pack(fill="x",pady=(2,8)); self.vision=tk.StringVar(value="等待画面……"); ttk.Label(vision_box,textvariable=self.vision,wraplength=790,justify="left").pack(fill="x")
  compare_box=ttk.LabelFrame(f,text="三人格同输入决策对比（一次4B语义评分）",padding=8); compare_box.pack(fill="x",pady=(0,8))
  self.compare_vars={}
  for column,(character_id,title) in enumerate((("eous","01／伊埃斯"),("06","06"),("18","18"))):
   panel=ttk.LabelFrame(compare_box,text=title,padding=7); panel.grid(row=0,column=column,sticky="nsew",padx=3)
   value=tk.StringVar(value="等待对比模式数据……"); self.compare_vars[character_id]=value
   ttk.Label(panel,textvariable=value,wraplength=340,justify="left").pack(fill="x")
   compare_box.columnconfigure(column,weight=1)
  self.log=tk.Text(f,height=10,state="disabled"); self.log.pack(fill="both",expand=True,pady=(12,0))
 def config(self):
  d=json.loads(CONFIG.read_text(encoding="utf-8")); u=str(d.get("audio_ws_url","")); v=str(d.get("vision_ws_url",""));
  if not u.startswith(("ws://","wss://")): raise RuntimeError("请配置 audio_ws_url")
  if not v.startswith(("ws://","wss://")): raise RuntimeError("请配置 vision_ws_url")
  return d
 def toggle(self):
  if self.running: self.stop_event.set(); return
  try: cfg=self.config()
  except Exception as e: messagebox.showerror("配置错误",str(e)); return
  self.running=True; self.stop_event.clear(); self.button.configure(text="停止采集"); threading.Thread(target=self._run,args=(cfg,),daemon=True).start()
 def open_web(self): webbrowser.open(self.config().get("web_url","http://127.0.0.1:6006/"))
 def _run(self,cfg):
  try:
   self.ws=websocket.create_connection(cfg["audio_ws_url"],timeout=8,enable_multithread=True); self.ws.settimeout(1)
   self.vision_ws=websocket.create_connection(cfg["vision_ws_url"],timeout=15,enable_multithread=True); self.vision_ws.settimeout(1)
   self.events.put(("connection","已连接云机音频6006 + 视觉6008")); threading.Thread(target=self._sender,daemon=True).start(); threading.Thread(target=self._receiver,daemon=True).start(); threading.Thread(target=self._video_sender,daemon=True).start(); threading.Thread(target=self._vision_receiver,daemon=True).start(); threading.Thread(target=self._camera_loop,args=(cfg,),daemon=True).start()
   self.stream=sd.InputStream(samplerate=RATE,channels=1,dtype="float32",blocksize=512,device=cfg.get("microphone_device"),callback=self._callback); self.stream.start()
   while not self.stop_event.wait(.2): pass
  except Exception as e: self.events.put(("error",f"{type(e).__name__}: {e}"))
  finally: self._close(); self.events.put(("stopped",None))
 def _callback(self,data,_frames,_when,status):
  if status: self.events.put(("log",str(status)))
  block=np.asarray(data[:,0],dtype="<f4").tobytes()
  try: self.audio.put_nowait(block)
  except queue.Full:
   try: self.audio.get_nowait(); self.audio.put_nowait(block)
   except queue.Empty: pass
 def _sender(self):
  while not self.stop_event.is_set():
   try: b=self.audio.get(timeout=.2)
   except queue.Empty: continue
   try: self.ws.send_binary(b)
   except Exception as e: self.events.put(("error",f"发送中断：{e}")); self.stop_event.set()
 def _camera_loop(self,cfg):
  self.camera=cv2.VideoCapture(int(cfg.get("camera_device",0)))
  self.camera.set(cv2.CAP_PROP_FRAME_WIDTH,int(cfg.get("camera_width",640))); self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT,int(cfg.get("camera_height",360)))
  if not self.camera.isOpened(): self.events.put(("error","无法打开摄像头")); self.stop_event.set(); return
  period=1.0/max(1.0,float(cfg.get("camera_fps",5))); quality=int(cfg.get("jpeg_quality",70))
  while not self.stop_event.is_set():
   began=time.monotonic(); ok,frame=self.camera.read()
   if not ok: self.events.put(("log","摄像头读帧失败")); time.sleep(.2); continue
   ok,encoded=cv2.imencode(".jpg",frame,[cv2.IMWRITE_JPEG_QUALITY,quality])
   if ok:
    try: self.video.put_nowait(encoded.tobytes())
    except queue.Full:
     try: self.video.get_nowait(); self.video.put_nowait(encoded.tobytes())
     except queue.Empty: pass
   self.stop_event.wait(max(0,period-(time.monotonic()-began)))
 def _video_sender(self):
  while not self.stop_event.is_set():
   try: b=self.video.get(timeout=.2)
   except queue.Empty: continue
   try: self.vision_ws.send_binary(b)
   except Exception as e: self.events.put(("error",f"视频发送中断：{e}")); self.stop_event.set()
 def _receiver(self):
  while not self.stop_event.is_set():
   try: raw=self.ws.recv()
   except websocket.WebSocketTimeoutException: continue
   except Exception as e: self.events.put(("error",f"连接断开：{e}")); self.stop_event.set(); return
   if raw:
    try: self.events.put(("message",json.loads(raw)))
    except Exception: pass
 def _vision_receiver(self):
  while not self.stop_event.is_set():
   try: raw=self.vision_ws.recv()
   except websocket.WebSocketTimeoutException: continue
   except Exception as e: self.events.put(("error",f"视觉连接断开：{e}")); self.stop_event.set(); return
   if raw:
    try: self.events.put(("message",json.loads(raw)))
    except Exception: pass
 def _drain(self):
  try:
   while self.root.winfo_exists():
    try: kind,v=self.events.get_nowait()
    except queue.Empty: break
    try:
     if kind=="connection": self.connection.set(v)
     elif kind=="error": self.connection.set(v); self._write(v)
     elif kind=="log": self._write(v)
     elif kind=="stopped": self.running=False; self.button.configure(text="启动摄像头/麦克风")
     elif kind=="message": self._show(v)
    except Exception as e:
     _record_crash(" ui-message",type(e),e,e.__traceback__)
     self.connection.set(f"UI数据异常（已忽略）：{type(e).__name__}: {e}")
  except tk.TclError: return
  self.root.after(50,self._drain)
 def _decision_text(self,r,shared=None):
  shared=shared or {}; mr=r.get("model_result") or shared or {}; facts=r.get("facts") or {}; session=r.get("session") or {}; selected=str(r.get("selected_action") or "—"); name=str(r.get("selected_action_name") or selected); fallback=str(r.get("fallback_action") or "—"); fallback_name=str(r.get("fallback_action_name") or fallback); scores=(r.get("decision_scores") or {}).get(selected) or {}; is_fallback=r.get("selection_source")!="model"; latency=r.get("model_latency_ms") or mr.get("latency_ms") or "—"; model_input="原图+结构化" if r.get("model_image_attached") or mr.get("image_attached") else "仅结构化"; reason=mr.get("reason") or r.get("model_error") or "规则回退"; rejection=f"\n拒绝原因：{r.get('rejection_reason')}" if r.get("rejection_reason") else ""
  return f"最终动作：{selected}（{name}）\n是否规则回退：{'是' if is_fallback else '否'} ｜ 阶段：{session.get('phase','—')}\n语义：{scores.get('semantic_fit','—')} ｜ 人格：{scores.get('personality_fit','—')}\n动态：{scores.get('dynamic_state_fit','—')} ｜ 上下文：{scores.get('context_fit','—')}\n历史：{scores.get('history_penalty','—')} ｜ 切换：{scores.get('transition_penalty','—')}\n最终分：{scores.get('final_score','—')} ｜ 候选：{len(r.get('allowed_actions') or [])}个\n4B耗时：{latency}ms ｜ 输入：{model_input}\n回退预案：{fallback}（{fallback_name}）\n融合语音：{facts.get('asr_stage','idle')} / {facts.get('intent','unknown')} / {facts.get('speech_text') or '（无）'}\n共享4B场景理由：{reason}\n本人格选择依据：{r.get('decision_reason') or '—'}{rejection}"
 def _show(self,m):
  t=m.get("type")
  if t=="meter": self.rms.set(m.get("rms",0)); self.vad.set(m.get("vad",0)); self.connection.set("云端状态："+str(m.get("phase","")))
  elif t in ("ready","guide"): self.guide.set(m.get("text",""))
  elif t=="partial": self.subtitle.set("实时："+(m.get("text") or ""))
  elif t=="result": self.subtitle.set(m.get("text") or "（没有识别出文字）")
  elif t=="audio_state":
   s=m.get("state") or {}; self.guide.set("音频阶段："+str(s.get("asr_stage","idle"))+" ｜ 意图："+str(s.get("semantic_intent","unknown"))+" ｜ 关键词："+str(s.get("keyword","none")))
  elif t=="character_compare_state":
   self.compare_mode=True; comparison=m.get("comparison") or {}; shared=comparison.get("shared_model_result") or {}; decisions=comparison.get("characters") or {}
   self.character.set("云端模式：01／伊埃斯、06、18 同输入并排对比")
   for character_id in ("eous","06","18"):
    r=decisions.get(character_id) or {}
    self.compare_vars[character_id].set(self._decision_text(r,shared))
   self._write("三人格对比 ｜ "+" ｜ ".join(f"{cid}:{(decisions.get(cid) or {}).get('selected_action','—')}" for cid in ("eous","06","18"))+f" ｜ 共享4B耗时 {shared.get('latency_ms','—')}ms ｜ 理由 {shared.get('reason') or comparison.get('shared_model_error') or '规则回退'}")
  elif t=="agent_state":
   r=m.get("result") or {}; mr=r.get("model_result") or {}; facts=r.get("facts") or {}; session=r.get("session") or {}; char=r.get("character") or {}; actual=str(char.get("id") or "unknown"); revision=str(char.get("revision") or "—"); self.character.set(f"期望人格：{self.expected_character} ｜ 云端实际人格：{actual}（{revision}）"); mismatch=actual!="unknown" and actual!=self.expected_character
   if self.compare_mode: self.character.set("云端模式：01／伊埃斯、06、18 同输入并排对比")
   if mismatch and not self.compare_mode and not self.character_mismatch_logged: self._write(f"人格不一致：本机选择 {self.expected_character}，请用 --character {self.expected_character} 重启云端服务"); self.character_mismatch_logged=True
   if actual in self.compare_vars: self.compare_vars[actual].set(self._decision_text(r))
   selected=str(r.get("selected_action","—")); selected_name=str(r.get("selected_action_name") or selected); source="4B语义+本地人格融合" if r.get("selection_source")=="model" else "人格规则回退"; latency=r.get("model_latency_ms") or mr.get("latency_ms") or "—"; self._write(f"最终动作 {selected}（{selected_name}） ｜ {source} ｜ 人格 {actual} ｜ 阶段 {session.get('phase')} ｜ 4B耗时 {latency}ms ｜ "+str(mr.get("reason") or r.get("model_error") or "规则回退"))
  elif t=="vision_state":
   s=m.get("state") or {}; meta=s.get("meta") or {}; perf=meta.get("performance") or {}; target=s.get("face_target_screen") or {}; identity=s.get("identity") or {}; gesture=s.get("hand_gesture") or s.get("gesture") or "none"; summary=(f"人物：{s.get('person_present')} ｜ 主用户：{s.get('primary_user_detected')} ｜ 对视：{s.get('eye_contact')} ｜ 面部情绪：{s.get('face_emotion','unknown')}\n手势：{gesture} ｜ 手势置信度：{float(s.get('hand_gesture_score') or 0):.3f} ｜ 距离：{s.get('distance_level')} ｜ 趋势：{s.get('distance_trend')}\nYOLO人物置信度：{float(s.get('confidence') or 0):.3f} ｜ 用户：{identity.get('display_label') or identity.get('status','unknown')}\n脸部方向：水平 {float(target.get('azimuth_degrees') or 0):.1f}° / 垂直 {float(target.get('elevation_degrees') or 0):.1f}° ｜ 画面坐标 X={float(target.get('x_normalized') or 0):.2f}, Y={float(target.get('y_normalized') or 0):.2f}\n性能：总耗时 {float(perf.get('vision_total_ms') or 0):.1f}ms ｜ YOLO {float(perf.get('yolo_ms') or 0):.1f}ms ｜ 人脸 {float(perf.get('face_ms') or 0):.1f}ms ｜ 情绪 {float(perf.get('emotion_call_ms') or 0):.1f}ms")
   self.vision.set(summary); self.connection.set("视觉云端处理中")
   now=time.monotonic()
   if summary!=self.last_vision_log or now-self.last_vision_log_at>=2: self._write(summary); self.last_vision_log=summary; self.last_vision_log_at=now
 def _write(self,s):
  self.log.configure(state="normal"); self.log.insert("end",time.strftime("%H:%M:%S ")+str(s)+"\n")
  lines=int(self.log.index("end-1c").split(".")[0])
  if lines>1200: self.log.delete("1.0",f"{lines-1000}.0")
  self.log.see("end"); self.log.configure(state="disabled")
 def _close(self):
  if self.stream:
   try: self.stream.stop(); self.stream.close()
   except Exception: pass
  if self.ws:
   try: self.ws.close()
   except Exception: pass
  if self.vision_ws:
   try: self.vision_ws.close()
   except Exception: pass
  if self.camera:
   try: self.camera.release()
   except Exception: pass
 def close(self): self.stop_event.set(); self.root.after(250,self.root.destroy)
if __name__=="__main__":
 _install_crash_logging()
 try:
  root=tk.Tk(); BombuClient(root); root.mainloop()
 except BaseException as e:
  _record_crash(" fatal-main",type(e),e,e.__traceback__)
  raise
