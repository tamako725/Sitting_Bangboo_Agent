"""Windows microphone client; all VAD, ASR and decisions run in Agent."""
from __future__ import annotations
import json, queue, threading, time, webbrowser
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk
import numpy as np
import sounddevice as sd
import websocket

ROOT=Path(__file__).resolve().parent; CONFIG=ROOT/"client_config.json"; RATE=16000
class BombuClient:
 def __init__(self,root):
  self.root=root; root.title("邦布 Windows 采集端"); root.geometry("780x560")
  self.events=queue.Queue(); self.audio=queue.Queue(maxsize=16); self.stop_event=threading.Event(); self.ws=None; self.stream=None; self.running=False
  self._ui(); root.after(50,self._drain); root.protocol("WM_DELETE_WINDOW",self.close)
 def _ui(self):
  f=ttk.Frame(self.root,padding=18); f.pack(fill="both",expand=True)
  ttk.Label(f,text="邦布 Windows 采集端",font=("Microsoft YaHei UI",20,"bold")).pack(anchor="w")
  ttk.Label(f,text="本机只采集麦克风；VAD、ASR、Qwen 与动作决策均在云机运行。").pack(anchor="w",pady=(4,14))
  row=ttk.Frame(f); row.pack(fill="x"); self.button=ttk.Button(row,text="启动麦克风",command=self.toggle); self.button.pack(side="left"); ttk.Button(row,text="打开网页测试面板",command=self.open_web).pack(side="left",padx=10)
  self.connection=tk.StringVar(value="尚未启动"); ttk.Label(f,textvariable=self.connection).pack(anchor="w",pady=10)
  meter=ttk.LabelFrame(f,text="云端音频状态",padding=12); meter.pack(fill="x")
  self.rms=tk.DoubleVar(); self.vad=tk.DoubleVar(); ttk.Label(meter,text="RMS").grid(row=0,column=0,sticky="w"); ttk.Progressbar(meter,variable=self.rms,maximum=.04).grid(row=1,column=0,sticky="ew",padx=(0,12)); ttk.Label(meter,text="Silero VAD").grid(row=0,column=1,sticky="w"); ttk.Progressbar(meter,variable=self.vad,maximum=1).grid(row=1,column=1,sticky="ew"); meter.columnconfigure((0,1),weight=1)
  self.guide=tk.StringVar(value="建立 SSH 隧道后启动麦克风。"); ttk.Label(f,textvariable=self.guide,wraplength=730).pack(fill="x",pady=12)
  self.subtitle=tk.StringVar(value="等待说话……"); ttk.Label(f,text="ASR 字幕",font=("Microsoft YaHei UI",12,"bold")).pack(anchor="w"); ttk.Label(f,textvariable=self.subtitle,wraplength=730,font=("Microsoft YaHei UI",17)).pack(fill="x",pady=8)
  self.action=tk.StringVar(value="动作：—"); ttk.Label(f,textvariable=self.action,font=("Microsoft YaHei UI",13,"bold")).pack(anchor="w")
  self.log=tk.Text(f,height=10,state="disabled"); self.log.pack(fill="both",expand=True,pady=(12,0))
 def config(self):
  d=json.loads(CONFIG.read_text(encoding="utf-8")); u=str(d.get("audio_ws_url",""));
  if not u.startswith(("ws://","wss://")): raise RuntimeError("请配置 audio_ws_url")
  return d
 def toggle(self):
  if self.running: self.stop_event.set(); return
  try: cfg=self.config()
  except Exception as e: messagebox.showerror("配置错误",str(e)); return
  self.running=True; self.stop_event.clear(); self.button.configure(text="停止麦克风"); threading.Thread(target=self._run,args=(cfg,),daemon=True).start()
 def open_web(self): webbrowser.open(self.config().get("web_url","http://127.0.0.1:18879/"))
 def _run(self,cfg):
  try:
   self.ws=websocket.create_connection(cfg["audio_ws_url"],timeout=8,enable_multithread=True); self.ws.settimeout(1); self.events.put(("connection","已连接云机音频链路")); threading.Thread(target=self._sender,daemon=True).start(); threading.Thread(target=self._receiver,daemon=True).start()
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
 def _receiver(self):
  while not self.stop_event.is_set():
   try: raw=self.ws.recv()
   except websocket.WebSocketTimeoutException: continue
   except Exception as e: self.events.put(("error",f"连接断开：{e}")); self.stop_event.set(); return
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
    elif kind=="stopped": self.running=False; self.button.configure(text="启动麦克风")
    elif kind=="message": self._show(v)
  except queue.Empty: pass
  self.root.after(50,self._drain)
 def _show(self,m):
  t=m.get("type")
  if t=="meter": self.rms.set(m.get("rms",0)); self.vad.set(m.get("vad",0)); self.connection.set("云端状态："+str(m.get("phase","")))
  elif t in ("ready","guide"): self.guide.set(m.get("text",""))
  elif t=="partial": self.subtitle.set("实时："+(m.get("text") or ""))
  elif t=="result": self.subtitle.set(m.get("text") or "（没有识别出文字）")
  elif t=="agent_state": self.action.set("动作："+str((m.get("result") or {}).get("selected_action","—")))
 def _write(self,s): self.log.configure(state="normal"); self.log.insert("end",time.strftime("%H:%M:%S ")+str(s)+"\n"); self.log.see("end"); self.log.configure(state="disabled")
 def _close(self):
  if self.stream:
   try: self.stream.stop(); self.stream.close()
   except Exception: pass
  if self.ws:
   try: self.ws.close()
   except Exception: pass
 def close(self): self.stop_event.set(); self.root.after(250,self.root.destroy)
if __name__=="__main__": root=tk.Tk(); BombuClient(root); root.mainloop()
