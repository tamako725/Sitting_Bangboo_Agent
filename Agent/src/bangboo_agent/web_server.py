from __future__ import annotations
import argparse, json, time
from aiohttp import WSMsgType, web
from .config import load_config, with_runtime_overrides
from .experience import ExperienceEngine, OpenAICompatibleSelector
from .web_audio import WebAudioBridge

def make_snapshot(c, seq):
    touching=bool(c.get("touch_active",False))
    return {"sequence":seq,"monotonic_at":time.monotonic(),"lines":{
      "B":{"stale":False,"data":{"primary_user_detected":bool(c.get("face_present",False)),"eye_contact":bool(c.get("eye_contact",False)),"hand_gesture":str(c.get("gesture","none")),"track_id":"web-test-visitor"}},
      "C":{"stale":False,"data":{"state":{"speech_detected":bool(c.get("speech_detected",False)),"asr_text":str(c.get("asr_text","")),"asr_is_final":bool(c.get("asr_is_final",False)),"semantic_intent":str(c.get("intent","unknown")),"semantic_intent_confidence":float(c.get("confidence",0)),"keyword":str(c.get("keyword","none")),"abuse_level":int(c.get("abuse_level",0))}}},
      "D":{"stale":False,"data":{"touch_state":{"touch_detected":touching,"touch_area":str(c.get("touch_area","none")),"force":float(c.get("touch_force",0)),"rough":bool(c.get("rough_touch",False))},"safety_state":{"emergency_stop":bool(c.get("emergency_stop",False))}}}}}

async def health(r): return web.json_response({"ok":True,"service":"bangboo-agent-test","asr":r.app["audio"].recognizer.info(),"character":r.app["core"].character["id"],"character_revision":r.app["core"].character["revision"]})
async def state(r): return web.json_response(r.app["latest"])
async def index(r): return web.FileResponse(r.app["web_index"],headers={"Cache-Control":"no-store"})
async def simulate(r):
    p=await r.json(); r.app["sequence"]+=1
    result=r.app["core"].update(p.get("snapshot") or make_snapshot(p.get("controls") or {},r.app["sequence"]),commit=bool(p.get("commit",False)))
    r.app["latest"]={"status":"ready","sequence":r.app["sequence"],"result":result}
    return web.json_response(r.app["latest"])
async def audio_ws(r):
    ws=web.WebSocketResponse(max_msg_size=2*1024*1024,heartbeat=15); await ws.prepare(r); await r.app["audio"].session(ws); return ws
async def state_ws(r):
    ws=web.WebSocketResponse(max_msg_size=262144,heartbeat=15); await ws.prepare(r); await ws.send_json({"type":"ready","channel":"state"})
    async for m in ws:
      if m.type==WSMsgType.TEXT:
       try:
        p=json.loads(m.data); r.app["sequence"]+=1
        result=r.app["core"].update(p.get("snapshot") or make_snapshot(p.get("controls") or {},r.app["sequence"]),commit=bool(p.get("commit",False)))
        await ws.send_json({"type":"agent_state","result":result})
       except Exception as e: await ws.send_json({"type":"error","error":f"{type(e).__name__}: {e}"})
    return ws
async def cleanup(app): app["audio"].close()

def main(root):
    p=argparse.ArgumentParser(); p.add_argument("--host",default="127.0.0.1"); p.add_argument("--port",type=int,default=6006); p.add_argument("--config",default=str(root/"config"/"agent.toml")); p.add_argument("--llm",action="store_true"); p.add_argument("--llm-endpoint",default="http://127.0.0.1:8001/v1"); p.add_argument("--llm-model",default="qwen3-vl-4b-instruct"); p.add_argument("--llm-timeout",type=float,default=8.0); p.add_argument("--character",choices=("eous","06","18"),help="启动时固定人格"); a=p.parse_args()
    config=load_config(a.config)
    config=with_runtime_overrides(config,character_id=a.character)
    selector=OpenAICompatibleSelector(a.llm_endpoint,a.llm_model,a.llm_timeout) if a.llm else None
    core=ExperienceEngine(selector,config["character"]["profile"]); cfg=dict(config["audio_input"]); cfg["asr_enabled"]=True
    app=web.Application(client_max_size=2*1024*1024); app["core"]=core; app["audio"]=WebAudioBridge(cfg,core); app["sequence"]=0; app["latest"]={"status":"ready","result":None}; app["web_index"]=root/"client_example"/"web"/"index.html"
    async def audio_state(r): return web.json_response(r.app["audio"].latest_state())
    app.router.add_get("/",index); app.router.add_get("/healthz",health); app.router.add_get("/api/v1/test/state",state); app.router.add_get("/api/v1/audio-state",audio_state); app.router.add_post("/api/v1/test/simulate",simulate); app.router.add_get("/ws/audio",audio_ws); app.router.add_get("/ws/state",state_ws); app.on_cleanup.append(cleanup)
    print(f"[agent-test] http://{a.host}:{a.port} llm={a.llm} character={config['character']['profile']['id']}",flush=True); web.run_app(app,host=a.host,port=a.port,access_log=None,print=None); return 0
