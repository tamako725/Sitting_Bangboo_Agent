"""Windows microphone client; all VAD, ASR and decisions run in Agent."""
from __future__ import annotations
import json, queue, threading, time, webbrowser
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk
import cv2
import numpy as np
import sounddevice as sd
import websocket

ROOT=Path(__file__).resolve().parent; CONFIG=ROOT/"client_config.json"; RATE=16000
class BombuClient:
 def __init__(self,root):
  self.root=root; root.title("邦布 Windows 采集端"); root.geometry("860x820")
  self.events=queue.Queue(); self.audio=queue.Queue(maxsize=16); self.video=queue.Queue(maxsize=2); self.stop_event=threading.Event(); self.ws=None; self.vision_ws=None; self.stream=None; self.camera=None; self.running=False; self.last_vision_log=""; self.last_vision_log_at=0.0
  self._ui(); root.after(50,self._drain); root.protocol("WM_DELETE_WINDOW",self.close)
 def _ui(self):
  f=ttk.Frame(self.root,padding=18); f.pack(fill="both",expand=True)
  ttk.Label(f,text="邦布 Windows 采集端",font=("Microsoft YaHei UI",20,"bold")).pack(anchor="w")
  ttk.Label(f,text="本机只采集摄像头和麦克风；视觉、VAD、ASR、Qwen 与动作决策均在云机运行。").pack(anchor="w",pady=(4,14))
  row=ttk.Frame(f); row.pack(fill="x"); self.button=ttk.Button(row,text="启动摄像头/麦克风",command=self.toggle); self.button.pack(side="left"); ttk.Button(row,text="打开网页测试面板",command=self.open_web).pack(side="left",padx=10)
  self.connection=tk.StringVar(value="尚未启动"); ttk.Label(f,textvariable=self.connection).pack(anchor="w",pady=10)
  meter=ttk.LabelFrame(f,text="云端音频状态",padding=12); meter.pack(fill="x")
  self.rms=tk.DoubleVar(); self.vad=tk.DoubleVar(); ttk.Label(meter,text="RMS").grid(row=0,column=0,sticky="w"); ttk.Progressbar(meter,variable=self.rms,maximum=.04).grid(row=1,column=0,sticky="ew",padx=(0,12)); ttk.Label(meter,text="Silero VAD").grid(row=0,column=1,sticky="w"); ttk.Progressbar(meter,variable=self.vad,maximum=1).grid(row=1,column=1,sticky="ew"); meter.columnconfigure((0,1),weight=1)
  self.guide=tk.StringVar(value="建立 SSH 隧道后启动麦克风。"); ttk.Label(f,textvariable=self.guide,wraplength=730).pack(fill="x",pady=12)
  self.subtitle=tk.StringVar(value="等待说话……"); ttk.Label(f,text="ASR 字幕",font=("Microsoft YaHei UI",12,"bold")).pack(anchor="w"); ttk.Label(f,textvariable=self.subtitle,wraplength=810,font=("Microsoft YaHei UI",17)).pack(fill="x",pady=8)
  vision_box=ttk.LabelFrame(f,text="云端视觉判定",padding=10); vision_box.pack(fill="x",pady=(2,8)); self.vision=tk.StringVar(value="等待画面……"); ttk.Label(vision_box,textvariable=self.vision,wraplength=790,justify="left").pack(fill="x")
  self.action=tk.StringVar(value="动作：—"); ttk.Label(f,textvariable=self.action,font=("Microsoft YaHei UI",13,"bold")).pack(anchor="w")
  self.action_detail=tk.StringVar(value=""); ttk.Label(f,textvariable=self.action_detail,wraplength=810,justify="left").pack(fill="x",pady=(2,4))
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
   while True:
    kind,v=self.events.get_nowait()
    if kind=="connection": self.connection.set(v)
    elif kind=="error": self.connection.set(v); self._write(v)
    elif kind=="log": self._write(v)
    elif kind=="stopped": self.running=False; self.button.configure(text="启动摄像头/麦克风")
    elif kind=="message": self._show(v)
  except queue.Empty: pass
  self.root.after(50,self._drain)
 def _show(self,m):
  t=m.get("type")
  if t=="meter": self.rms.set(m.get("rms",0)); self.vad.set(m.get("vad",0)); self.connection.set("云端状态："+str(m.get("phase","")))
  elif t in ("ready","guide"): self.guide.set(m.get("text",""))
  elif t=="partial": self.subtitle.set("实时："+(m.get("text") or ""))
  elif t=="result": self.subtitle.set(m.get("text") or "（没有识别出文字）")
  elif t=="audio_state":
   s=m.get("state") or {}; self.guide.set("音频阶段："+str(s.get("asr_stage","idle"))+" ｜ 意图："+str(s.get("semantic_intent","unknown"))+" ｜ 关键词："+str(s.get("keyword","none")))
  elif t=="agent_state":
   r=m.get("result") or {}; mr=r.get("model_result") or {}; facts=r.get("facts") or {}; session=r.get("session") or {}; selected=str(r.get("selected_action","—")); selected_name=str(r.get("selected_action_name") or selected); fallback=str(r.get("fallback_action","—")); fallback_name=str(r.get("fallback_action_name") or fallback); source="4B选择" if r.get("selection_source")=="model" else "规则回退"; action_label=f"{selected}（{selected_name}）"; fallback_label=f"{fallback}（{fallback_name}）"; model_input="原图+结构化" if r.get("model_image_attached") else "仅结构化"; latency=r.get("model_latency_ms") or mr.get("latency_ms") or "—"; self.action.set(f"最终动作：{action_label} ｜ {source} ｜ 交互阶段：{session.get('phase','—')}"); self.action_detail.set(f"动作码顺序：M-U-I-E ｜ 4B置信度：{mr.get('confidence','—')} ｜ 4B耗时：{latency}ms ｜ 输入：{model_input}\n候选：{len(r.get('allowed_actions') or [])}个 ｜ 规则回退：{fallback_label}\n融合语音：{facts.get('asr_stage','idle')} / {facts.get('intent','unknown')} / {facts.get('speech_text') or '（无）'}\n4B理由：{mr.get('reason') or r.get('model_error') or '规则回退'}"+(f"\n拒绝原因：{r.get('rejection_reason')}" if r.get('rejection_reason') else "")); self._write(f"最终动作 {action_label} ｜ {source} ｜ 阶段 {session.get('phase')} ｜ 输入 {model_input} ｜ 4B耗时 {latency}ms ｜ 4B {mr.get('confidence','—')} ｜ "+str(mr.get("reason") or r.get("model_error") or "规则回退"))
  elif t=="vision_state":
   s=m.get("state") or {}; meta=s.get("meta") or {}; perf=meta.get("performance") or {}; target=s.get("face_target_screen") or {}; identity=s.get("identity") or {}; gesture=s.get("hand_gesture") or s.get("gesture") or "none"; summary=(f"人物：{s.get('person_present')} ｜ 主用户：{s.get('primary_user_detected')} ｜ 对视：{s.get('eye_contact')} ｜ 面部情绪：{s.get('face_emotion','unknown')}\n手势：{gesture} ｜ 手势置信度：{float(s.get('hand_gesture_score') or 0):.3f} ｜ 距离：{s.get('distance_level')} ｜ 趋势：{s.get('distance_trend')}\nYOLO人物置信度：{float(s.get('confidence') or 0):.3f} ｜ 用户：{identity.get('display_label') or identity.get('status','unknown')}\n脸部方向：水平 {float(target.get('azimuth_degrees') or 0):.1f}° / 垂直 {float(target.get('elevation_degrees') or 0):.1f}° ｜ 画面坐标 X={float(target.get('x_normalized') or 0):.2f}, Y={float(target.get('y_normalized') or 0):.2f}\n性能：总耗时 {float(perf.get('vision_total_ms') or 0):.1f}ms ｜ YOLO {float(perf.get('yolo_ms') or 0):.1f}ms ｜ 人脸 {float(perf.get('face_ms') or 0):.1f}ms ｜ 情绪 {float(perf.get('emotion_call_ms') or 0):.1f}ms")
   self.vision.set(summary); self.connection.set("视觉云端处理中")
   now=time.monotonic()
   if summary!=self.last_vision_log or now-self.last_vision_log_at>=2: self._write(summary); self.last_vision_log=summary; self.last_vision_log_at=now
 def _write(self,s): self.log.configure(state="normal"); self.log.insert("end",time.strftime("%H:%M:%S ")+str(s)+"\n"); self.log.see("end"); self.log.configure(state="disabled")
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
if __name__=="__main__": root=tk.Tk(); BombuClient(root); root.mainloop()
