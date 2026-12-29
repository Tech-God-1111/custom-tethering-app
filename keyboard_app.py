from __future__ import annotations
from collections import deque
from datetime import datetime, timezone
from threading import Lock
from flask import Flask, jsonify, request, render_template_string
try:
    import mido
except ImportError:
    mido = None

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Yamaha Intelligence · PSR-I500</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono&family=Manrope:wght@400;600;700;800&display=swap');
:root{color-scheme:dark;--bg:#07111f;--panel:#0d1c2feF;--line:#29445b;--text:#edf5ff;--muted:#91a6bd;--cyan:#63d9ed;--green:#70e0b0;--mono:'DM Mono',monospace;--sans:Manrope,Segoe UI,sans-serif}*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 12% 0%,#173a59,transparent 42%),radial-gradient(ellipse at 90% 40%,#102b4b,transparent 40%),var(--bg);color:var(--text);font-family:var(--sans);min-height:100vh}.shell{width:min(1400px,calc(100% - 36px));margin:auto;padding:24px 0}.panel{background:var(--panel);border:1px solid #29445b99;border-radius:19px;box-shadow:0 18px 55px #0004;padding:22px}.top{display:flex;align-items:center;justify-content:space-between}.brand{display:flex;align-items:center;gap:14px}.mark{width:48px;height:48px;display:grid;place-items:center;border-radius:14px;background:linear-gradient(140deg,#64d8ed,#3266c4);color:#061522;font-size:28px;font-weight:800}.eyebrow{font:10px var(--mono);letter-spacing:1.8px;color:#7daac8}.brand h1{font-size:17px;letter-spacing:1px;margin:3px 0}.brand h1 span{color:var(--cyan)}.brand p{margin:0;color:var(--muted);font-size:11px}.status{font:10px var(--mono);color:var(--muted)}.status i{display:inline-block;width:8px;height:8px;border-radius:50%;background:#e5bd7d;margin-right:8px}.hero{padding:42px 5px 28px}.hero h2{font-size:clamp(32px,5vw,52px);letter-spacing:-2px;margin:8px 0}.hero em{font-style:normal;color:var(--cyan)}.hero p,.muted{color:var(--muted);font-size:12px;line-height:1.7}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.head{display:flex;justify-content:space-between;align-items:center;gap:10px}.head h3{font-size:19px;margin:5px 0}.tag{font:9px var(--mono);letter-spacing:1px;color:var(--green);border:1px solid #70e0b044;padding:7px 9px;border-radius:8px}.pending{color:#e5bd7d;border-color:#e5bd7d44}label{display:block;font:9px var(--mono);letter-spacing:1px;color:#8ca9c3;margin:13px 0 7px}input,select,textarea{width:100%;border:1px solid var(--line);border-radius:9px;background:#071727;color:var(--text);padding:11px;font:12px var(--sans)}textarea{resize:vertical}.row{display:grid;grid-template-columns:1fr 1fr;gap:10px}.three{display:grid;grid-template-columns:1fr 1fr .8fr;gap:10px}button{border:1px solid var(--line);border-radius:9px;padding:11px 14px;font:10px var(--mono);letter-spacing:.5px;cursor:pointer;color:#d8e8f6;background:#132a42}button.primary{background:linear-gradient(110deg,var(--cyan),#7fa7ff);color:#04121d;border:0;font-weight:600}button:hover{filter:brightness(1.12)}.actions{display:flex;gap:9px;margin-top:13px}.full{width:100%;margin-top:16px}.checks{display:flex;gap:22px;margin-top:15px}.checks label{display:flex;align-items:center;gap:7px;margin:0}.checks input{width:auto}.stats{display:flex;gap:30px;padding:13px 0;margin-top:14px;border-block:1px solid var(--line)}small{display:block;color:var(--muted);font:9px var(--mono)}strong{display:block;color:var(--cyan);font:12px var(--mono);margin-top:5px}.events{max-height:140px;overflow:auto}.event{display:flex;justify-content:space-between;padding:8px 2px;border-bottom:1px solid #fff1;font:10px var(--mono);color:#bed0df}.event b{color:var(--cyan)}.hint{margin-top:12px;padding:11px;border:1px solid var(--line);border-radius:9px;color:var(--muted);font-size:11px;line-height:1.6}.boundary ul{color:var(--muted);font-size:12px;line-height:2;padding-left:18px}.boundary b{color:#e1f1ff}footer{text-align:center;color:#647e96;font:9px var(--mono);letter-spacing:1px;padding:24px}@media(max-width:800px){.grid{grid-template-columns:1fr}.hero{padding:32px 4px 22px}.top{gap:10px}.status{max-width:100px;text-align:right}}@media(max-width:460px){.shell{width:calc(100% - 20px)}.panel{padding:16px}.brand h1{font-size:13px}.row,.three{grid-template-columns:1fr 1fr}.three>div:last-child{grid-column:span 2}.actions{flex-direction:column}}
</style></head><body><main class="shell">
<header class="panel top"><div class="brand"><div class="mark">Y</div><div><div class="eyebrow">PERFORMANCE INTELLIGENCE SYSTEM</div><h1>YAMAHA <span>INTELLIGENCE</span></h1><p>PSR-I500 · Keyboard companion</p></div></div><div class="status"><i id="dot"></i><span id="sys">INITIALISING</span></div></header>
<section class="hero"><div class="eyebrow">YOUR INSTRUMENT. YOUR CONTROL.</div><h2>Play with <em>intelligence.</em></h2><p>Observe real MIDI input, confirm your keyboard profile, and prepare accurate song-analysis requests.</p></section>
<section class="grid">
<article class="panel"><div class="head"><div><div class="eyebrow">01 / HARDWARE LINK</div><h3>USB · MIDI input</h3></div><span class="tag pending" id="midiTag">OFFLINE</span></div><p class="muted">Connect PSR-I500 via USB TO HOST. Incoming events only; this app never sends MIDI or changes keyboard controls.</p><label>INPUT PORT</label><select id="port"><option>Loading ports…</option></select><div class="actions"><button class="primary" id="connect">CONNECT MIDI</button><button id="disconnect">DISCONNECT</button><button id="refresh">↻ REFRESH</button></div><div class="stats"><div><small>ACTIVE NOTES</small><strong id="active">—</strong></div><div><small>LAST EVENT</small><strong id="last">Waiting</strong></div></div><div class="events" id="events"><div class="hint">No MIDI events received yet.</div></div></article>
<article class="panel"><div class="head"><div><div class="eyebrow">02 / SONG WORKSPACE</div><h3>Prepare a song</h3></div><span class="tag pending">AI TRAINING PENDING</span></div><p class="muted">Save the song identity and playing constraints. This is queued locally; no model is connected or simulated.</p><form id="song"><label>SONG TITLE *</label><input id="title" required maxlength="180" placeholder="e.g. Snowman"><label>ARTIST / VERSION</label><input id="artist" placeholder="e.g. Sia"><div class="row"><div><label>ARRANGEMENT</label><select id="difficulty"><option value="easy">Easiest playable</option><option value="faithful">Closest to original</option><option value="intermediate">Intermediate</option><option value="advanced">Advanced</option></select></div><div><label>PLAYING HAND</label><select id="hand"><option value="left_only">Left hand only</option><option value="both_hands">Both hands</option><option value="right_only">Right hand only</option></select></div></div><label>EXTRA INSTRUCTIONS</label><textarea id="notes" rows="3" placeholder="Avoid percussion, simple chords, preserve original feel…"></textarea><button class="primary full">SAVE ANALYSIS REQUEST →</button></form><div id="songResult" class="hint" hidden></div></article>
<article class="panel"><div class="head"><div><div class="eyebrow">03 / MANUAL CONFIRMATION</div><h3>Keyboard profile</h3></div><span class="tag">USER VERIFIED</span></div><p class="muted">Enter settings physically checked on the PSR-I500. MIDI does not reliably expose every panel setting.</p><form id="profile"><div class="row"><div><label>STYLE NUMBER</label><input id="styleNo" placeholder="e.g. 092"></div><div><label>STYLE NAME</label><input id="styleName" placeholder="6/8 OrchestraBallad"></div></div><div class="three"><div><label>TEMPO</label><input id="tempo" type="number" min="11" max="280" value="70"></div><div><label>TRANSPOSE</label><input id="transpose" type="number" min="-12" max="12" value="0"></div><div><label>TIME</label><select id="meter"><option>4/4</option><option>3/4</option><option>6/8</option><option>2/4</option><option>Other</option></select></div></div><div class="checks"><label><input id="acmp" type="checkbox"> ACMP ON</label><label><input id="sync" type="checkbox"> SYNC START</label></div><button class="primary full">SAVE CONFIRMED PROFILE</button></form><div id="profileResult" class="hint">No profile confirmed yet.</div></article>
<article class="panel boundary"><div class="eyebrow">04 / SYSTEM BOUNDARIES</div><h3>Truthful by design.</h3><ul><li><b>Observed:</b> MIDI notes and supported incoming messages.</li><li><b>Manually confirmed:</b> Style, tempo, transpose, meter and panel switches.</li><li><b>Pending:</b> Custom-trained song and Yamaha performance assistant.</li><li><b>Never:</b> Sends MIDI commands or changes physical keyboard settings.</li></ul><div class="eyebrow">● HUMAN-IN-THE-LOOP · NO GUESSED HARDWARE STATE</div></article>
</section><footer>YAMAHA INTELLIGENCE · PSR-I500 COMPANION · LOCAL DASHBOARD</footer></main>
<script>
const $=id=>document.getElementById(id);
async function api(url,opt={}){const r=await fetch(url,{headers:{'Content-Type':'application/json'},...opt});const d=await r.json();if(!r.ok)throw Error(d.error||'Request failed');return d}
async function ports(){const d=await api('/api/midi/ports');$('port').innerHTML='';if(!d.ports.length){let o=document.createElement('option');o.value='';o.textContent=d.message||'No MIDI input ports found';$('port').append(o)}else d.ports.forEach(n=>{let o=document.createElement('option');o.value=n;o.textContent=n;$('port').append(o)})}
async function poll(){try{let s=await api('/api/status');$('sys').textContent=s.midi_connected?'MIDI LINK ACTIVE':s.midi_available?'SYSTEM READY · MIDI OFFLINE':'MIDI DRIVER NOT INSTALLED';$('dot').style.background=s.midi_connected?'#70e0b0':'#e5bd7d';let m=await api('/api/midi/events');$('midiTag').textContent=m.connected?'CONNECTED':'OFFLINE';$('midiTag').classList.toggle('pending',!m.connected);$('active').textContent=m.active_notes.length?m.active_notes.map(n=>['C','C♯','D','D♯','E','F','F♯','G','G♯','A','A♯','B'][n%12]+(Math.floor(n/12)-1)).join(' · '):'—';$('last').textContent=m.events[0]?m.events[0].type.replace('_',' ').toUpperCase():'Waiting';$('events').innerHTML='';if(!m.events.length)$('events').innerHTML='<div class="hint">No MIDI events received yet.</div>';m.events.slice(0,12).forEach(e=>{let row=document.createElement('div');row.className='event';let a=document.createElement('span'),b=document.createElement('b');a.textContent=e.name?e.name+e.octave+' · velocity '+e.velocity:e.type;b.textContent=new Date(e.time).toLocaleTimeString();row.append(a,b);$('events').append(row)})}catch(e){$('sys').textContent='BACKEND UNAVAILABLE'}}
$('refresh').onclick=()=>ports().catch(e=>alert(e.message));$('connect').onclick=async()=>{try{await api('/api/midi/connect',{method:'POST',body:JSON.stringify({port:$('port').value})});poll()}catch(e){alert(e.message)}};$('disconnect').onclick=async()=>{await api('/api/midi/disconnect',{method:'POST',body:'{}'});poll()};
$('song').onsubmit=async e=>{e.preventDefault();try{let d=await api('/api/song/request',{method:'POST',body:JSON.stringify({song:$('title').value,artist:$('artist').value,difficulty:$('difficulty').value,playing_hand:$('hand').value,notes:$('notes').value})});$('songResult').hidden=false;$('songResult').textContent='✓ '+d.message+' Request saved: '+d.request.song}catch(x){$('songResult').hidden=false;$('songResult').textContent=x.message}};
$('profile').onsubmit=async e=>{e.preventDefault();try{let d=await api('/api/performance-profile',{method:'POST',body:JSON.stringify({style_number:$('styleNo').value,style_name:$('styleName').value,tempo:$('tempo').value,transpose:$('transpose').value,time_signature:$('meter').value,acmp:$('acmp').checked,sync_start:$('sync').checked})});$('profileResult').textContent='✓ Confirmed · '+(d.profile.style_number||'Style')+' '+d.profile.style_name+' · '+d.profile.tempo+' BPM · transpose '+d.profile.transpose}catch(x){$('profileResult').textContent=x.message}};
ports().catch(e=>console.warn(e));poll();setInterval(poll,1500);
</script></body></html>"""

class Monitor:
    def __init__(self):
        self.lock=Lock();self.port=None;self.name=None;self.events=deque(maxlen=80);self.active=set()
    def ports(self):
        if mido is None:return []
        try:return list(mido.get_input_names())
        except Exception:return []
    def disconnect(self):
        p,self.port=self.port,None
        if p:
            try:p.close()
            except Exception:pass
        with self.lock:self.name=None;self.active.clear()
    def connect(self,name):
        if mido is None:raise RuntimeError("MIDI support is missing. Install keyboard/requirements.txt.")
        if name not in self.ports():raise ValueError("MIDI input port not found. Refresh the list.")
        self.disconnect()
        def receive(msg):
            if msg.type not in {"note_on","note_off","control_change","program_change","pitchwheel"}:return
            item={"time":datetime.now(timezone.utc).isoformat(timespec="seconds"),"type":msg.type,"channel":getattr(msg,"channel",None)}
            if msg.type in {"note_on","note_off"}:
                n=int(msg.note);sounding=msg.type=="note_on" and int(msg.velocity)>0
                with self.lock:
                    if sounding:self.active.add(n)
                    else:self.active.discard(n)
                    item.update({"note":n,"name":("C","C♯","D","D♯","E","F","F♯","G","G♯","A","A♯","B")[n%12],"octave":n//12-1,"velocity":int(msg.velocity)})
                    self.events.appendleft(item)
            else:
                item.update(msg.dict())
                with self.lock:self.events.appendleft(item)
        self.port=mido.open_input(name,callback=receive);self.name=name
    def snapshot(self):
        with self.lock:return {"connected":self.port is not None,"port":self.name,"events":list(self.events),"active_notes":sorted(self.active)}

def create_app():
    app=Flask(__name__);monitor=Monitor();lock=Lock();state={"request":None,"profile":{"confirmed":False}}
    @app.get("/")
    def index():return render_template_string(PAGE)
    @app.get("/api/status")
    def status():
        s=monitor.snapshot();return jsonify({"midi_available":mido is not None,"midi_connected":s["connected"],"midi_port":s["port"],"ai_status":"training_pending","ai_ready":False})
    @app.get("/api/midi/ports")
    def midi_ports():return jsonify({"available":mido is not None,"ports":monitor.ports(),"message":None if mido is not None else "Install keyboard/requirements.txt to enable USB-MIDI."})
    @app.post("/api/midi/connect")
    def midi_connect():
        data=request.get_json(silent=True) or {};name=str(data.get("port","")).strip()
        if not name:return jsonify({"error":"Select a MIDI input port first."}),400
        try:monitor.connect(name)
        except Exception as exc:return jsonify({"error":str(exc)}),400
        return jsonify({"ok":True,"port":name})
    @app.post("/api/midi/disconnect")
    def midi_disconnect():monitor.disconnect();return jsonify({"ok":True})
    @app.get("/api/midi/events")
    def midi_events():return jsonify(monitor.snapshot())
    @app.post("/api/song/request")
    def song_request():
        data=request.get_json(silent=True) or {};song=str(data.get("song","")).strip()
        if not song:return jsonify({"error":"Enter a song title."}),400
        if len(song)>180:return jsonify({"error":"Song title is too long."}),400
        item={"song":song,"artist":str(data.get("artist","")).strip()[:120],"difficulty":str(data.get("difficulty","easy"))[:30],"playing_hand":str(data.get("playing_hand","left_only"))[:30],"notes":str(data.get("notes","")).strip()[:1200],"created_at":datetime.now(timezone.utc).isoformat(timespec="seconds"),"status":"queued_for_custom_ai_training"}
        with lock:state["request"]=item
        return jsonify({"ok":True,"request":item,"message":"Saved locally. The custom AI is not connected yet."})
    @app.get("/api/song/request/latest")
    def latest_request():
        with lock:return jsonify({"request":state["request"]})
    @app.post("/api/performance-profile")
    def save_profile():
        data=request.get_json(silent=True) or {}
        try:tempo=int(data.get("tempo",70));transpose=int(data.get("transpose",0))
        except (TypeError,ValueError):return jsonify({"error":"Tempo and transpose must be numbers."}),400
        if not 11<=tempo<=280:return jsonify({"error":"Tempo must be between 11 and 280."}),400
        if not -12<=transpose<=12:return jsonify({"error":"Transpose must be between -12 and +12."}),400
        p={"style_number":str(data.get("style_number","")).strip()[:8],"style_name":str(data.get("style_name","")).strip()[:80],"tempo":tempo,"transpose":transpose,"time_signature":str(data.get("time_signature","4/4"))[:8],"acmp":bool(data.get("acmp")),"sync_start":bool(data.get("sync_start")),"confirmed":True}
        with lock:state["profile"]=p
        return jsonify({"ok":True,"profile":p})
    @app.get("/api/performance-profile")
    def get_profile():
        with lock:return jsonify({"profile":state["profile"]})
    return app

if __name__=="__main__":
    create_app().run(host="127.0.0.1",port=5051,debug=False,threaded=True)
