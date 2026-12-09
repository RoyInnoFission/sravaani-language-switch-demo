const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {spawn} = require("node:child_process");
const sleep = ms => new Promise(done => setTimeout(done, ms));

async function main() {
  const microphone=process.argv.includes("--microphone");
  const long=process.argv.includes("--roundtrip");
  const page = microphone ? "http://127.0.0.1:17863/#microphone" : pathToFileURL(path.resolve("Language switch player.html")).href;
  const micArgs = microphone ? ["--use-fake-ui-for-media-stream","--use-fake-device-for-media-stream",
    "--use-file-for-fake-audio-capture="+path.resolve(long?".local-demo/hi-bn-hi.wav":".local-demo/acoustic-experiment/audio/844424930792645-188-m.wav")+"%noloop"] : [];
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), "sravaani-player-check-"));
  const browser = spawn("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",[
    "--headless=new","--disable-gpu","--disable-background-networking","--disable-sync",
    "--disable-extensions","--no-first-run","--no-default-browser-check","--mute-audio",
    "--remote-debugging-address=127.0.0.1","--remote-debugging-port=0",
    "--user-data-dir="+profile,"--window-size=1280,1000",...micArgs,"about:blank"
  ],{windowsHide:true,stdio:"ignore"});
  let socket;
  try {
    const portFile = path.join(profile,"DevToolsActivePort");
    for (let i=0; i<120 && !fs.existsSync(portFile); i++) await sleep(250);
    const port = fs.readFileSync(portFile,"utf8").split(/\r?\n/)[0];
    const targets = await (await fetch("http://127.0.0.1:"+port+"/json/list")).json();
    socket = new WebSocket(targets.find(t=>t.type==="page").webSocketDebuggerUrl);
    await new Promise((ok,fail)=>{socket.onopen=ok;socket.onerror=fail;});
    let seq=0;
    const pending=new Map(), errors=[];
    socket.onmessage=({data})=>{
      const m=JSON.parse(data);
      if(m.method==="Runtime.exceptionThrown") errors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
      if(pending.has(m.id)) {pending.get(m.id)(m);pending.delete(m.id);}
    };
    function call(method,params={}) {
      const id=++seq;
      return new Promise((ok,fail)=>{
        pending.set(id,m=>m.error?fail(Error(m.error.message)):ok(m.result));
        socket.send(JSON.stringify({id,method,params}));
      });
    }
    async function evaluate(expression) {
      const result=await call("Runtime.evaluate",{expression,returnByValue:true,awaitPromise:true,userGesture:true});
      if(result.exceptionDetails) throw Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text);
      return result.result.value;
    }
    await call("Runtime.enable");
    await call("Page.enable");
    await call("Page.navigate",{url:page});
    for(let i=0;i<60;i++) {
      if(await evaluate("document.getElementById('audio')?.readyState >= 2")) break;
      await sleep(200);
    }
    if(microphone) {
      const initial=long?"hi":"bn";
      const duration=long?27:7;
      const observed=await evaluate(`(async()=>{
        if(el('micView').hidden)throw Error('Microphone view is hidden');
        const wait=ms=>new Promise(r=>setTimeout(r,ms));
        el('micInitial').value='${initial}';
        el('micToggle').click();
        for(let i=0;i<450 && el('micButtonText').textContent!=='Stop microphone';i++){
          if(el('micStatus').dataset.error==='true')throw Error(el('micStatus').textContent);
          await wait(150);
        }
        if(el('micButtonText').textContent!=='Stop microphone')throw Error('Microphone did not start');
        const transitions=[], updates=[], start=performance.now();
        let priorTime="";
        let partialText=false; const scriptsSeen=new Set();
        while(Number(el('micClock').textContent)<${duration}){
          if(performance.now()-start>(${duration}*1000+12000))throw Error('Microphone clock stalled: '+el('micStatus').textContent);
          if(el('micStatus').dataset.error==='true')throw Error(el('micStatus').textContent);
          const lang=el('micLang').dataset.lang;
          const processed=el('micLag').textContent.split(' · ')[0];
          if(processed!==priorTime){updates.push([el('micClock').textContent,processed]);priorTime=processed;}
          if(lang && transitions.at(-1)?.lang!==lang)transitions.push({lang,wallSeconds:(performance.now()-start)/1000,captured:el('micClock').textContent,progress:el('micLag').textContent});
          partialText ||= !!el('micRows').querySelector('.words')?.textContent.trim();
          if(/[\u0900-\u097f]/u.test(el('micCaption').textContent))scriptsSeen.add("hi");
          if(/[\u0980-\u09ff]/u.test(el('micCaption').textContent))scriptsSeen.add("bn");
          await wait(100);
        }
        el('micToggle').click();
        for(let i=0;i<400 && el('micStage').textContent!=='Final';i++) {
          if(el('micStatus').dataset.error==='true')throw Error(el('micStatus').textContent);
          await wait(150);
        }
        return {transitions,updates,partialText,scriptsSeen:[...scriptsSeen],stage:el('micStage').textContent,switches:el('micSwitches').textContent,
          rows:el('micRows').textContent,progress:el('micLag').textContent};
      })()`);
      console.log(JSON.stringify(observed));
      assert.equal(observed.stage,"Final");
      assert.ok(observed.partialText);
      assert.ok(observed.transitions.some(x=>x.lang===initial));
      assert.ok(observed.transitions.some(x=>x.lang!==initial));
      assert.deepEqual(observed.scriptsSeen.sort(),["bn","hi"]);
      assert.ok(observed.transitions.length>=3 && observed.transitions.at(-1).lang===initial);
      assert.ok(/[\u0980-\u09ff]/u.test(observed.rows) && /[\u0900-\u097f]/u.test(observed.rows));
      assert.deepEqual(errors,[]);
      const preview=await call("Page.captureScreenshot",{format:"png"});
      fs.writeFileSync(path.join(__dirname,"microphone-preview.png"),Buffer.from(preview.data,"base64"));
      await call("Browser.close");
      return;
    }
    assert.equal(await evaluate("el('recording').options.length"),18);
    assert.equal(await evaluate("el('model').options.length"),3);
    assert.equal(await evaluate("el('nowLang').dataset.lang"),"bn");
    assert.equal(await evaluate("el('transcript').children[1].querySelector('.words').textContent"),"दिल वाले दुल्हनिया ले जाएंगे से");
    const observed=await evaluate(`(async()=>{
      const sequence = [];
      const inspect = () => {const s=el('nowLang').dataset.lang;
        if(sequence.at(-1)?.lang!==s) sequence.push({lang:s,t:audio.currentTime,row:el('transcript').querySelector('.active .tag')?.textContent});};
      inspect();
      const timer=setInterval(inspect,12);
      const end=new Promise((ok,fail)=>{audio.addEventListener('ended',ok,{once:true});setTimeout(()=>fail(Error('Audio did not finish')),9000);});
      el('play').click();await end;clearInterval(timer);inspect();return sequence;
    })()`);
    assert.deepEqual(observed.map(s=>s.lang),["bn","hi","bn"]);
    assert.deepEqual(observed.map(s=>s.row),["Bengali","Hindi","Bengali"]);
    assert.ok(Math.abs(observed[1].t-1.68)<.15 && Math.abs(observed[2].t-3.6)<.15);
    await evaluate("el('seek').value=2;el('seek').dispatchEvent(new Event('input'))");
    assert.equal(await evaluate("el('nowLang').dataset.lang"),"hi");
    await evaluate("el('model').value='current';el('model').dispatchEvent(new Event('change'))");
    assert.equal(await evaluate("el('nowLang').dataset.lang"),"bn");
    assert.equal(await evaluate("Math.round(audio.currentTime*100)"),200);
    assert.match(await evaluate("el('switches').textContent"),/Missed/);
    await evaluate("el('model').value='sensitive';el('model').dispatchEvent(new Event('change'));el('speed').value='.75';el('speed').dispatchEvent(new Event('change'));el('loop').click();");
    assert.ok(await evaluate("audio.loop && audio.playbackRate===.75"));
    const screenshot=await call("Page.captureScreenshot",{format:"png"});
    fs.writeFileSync(path.join(__dirname,"player-desktop.png"),Buffer.from(screenshot.data,"base64"));
    const checked=await evaluate(`(async()=>{
      let total=0;
      for(const c of clips) {
        const ready=new Promise((ok,fail)=>{audio.addEventListener('loadedmetadata',ok,{once:true});audio.addEventListener('error',fail,{once:true});});
        el('recording').value=c.id;el('recording').dispatchEvent(new Event('change'));await ready;
        if(Math.abs(audio.duration-c.duration)>.001)throw Error('wrong audio');
        for(const version of Object.keys(c.models)) {
          el('model').value=version;el('model').dispatchEvent(new Event('change'));
          for(const [i,s] of c.models[version].spans.entries()){
            jump((s.start_s+s.end_s)/2);
            const expected=s.text||'(No text decoded)';
            if(el('nowLang').dataset.lang!==s.language || el('transcript').querySelector('.active .words').textContent!==expected || el('caption').textContent!==expected)throw Error(c.id+' '+version+' '+i);
          }
          total++;
        }
      } return total;
    })()`);
    assert.equal(checked,54);
    await evaluate("el('recording').value=clips.find(c=>c.speaker==='219'&&c.id.includes('1167545')).id;chooseClip();el('model').value='sensitive';chooseRoute()");
    assert.match(await evaluate("el('switches').textContent"),/Extra/);
    await call("Emulation.setDeviceMetricsOverride",{width:390,height:844,deviceScaleFactor:1,mobile:false});
    assert.ok(await evaluate("document.documentElement.scrollWidth<=innerWidth"));
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({playback:observed,clipModelPairs:checked,tested:["seek","model switch keeps position","misses","extra switches","speed","loop","mobile layout"]}));
    await call("Browser.close");
  } finally {
    if(socket)socket.close();
    if(browser.exitCode===null)browser.kill();
  }
}
main().catch(e=>{console.error(e);process.exitCode=1;});
