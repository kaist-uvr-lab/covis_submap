const fs=require('fs'),vm=require('vm'),assert=require('assert');
const root=process.argv[2]||'D:/AI_Workspace/paper2_f18_results',html=fs.readFileSync(root+'/viewer.html','utf8');
const payload=html.match(/<script id="data" type="application\/json">([\s\S]*?)<\/script>/)[1],script=html.match(/<\/script><script>([\s\S]*?)<\/script>/)[1];
function ctx(){return{drawImage(){},fillRect(){},strokeRect(){}}}function el(id){return{id,value:({backbone:'pi3_l31',profile:'post',condition:'cache',method:'topk',query:'0'})[id]||'',textContent:'',children:[],appendChild(x){this.children.push(x)},getContext:ctx,addEventListener(e,f){this[e]=f},getBoundingClientRect(){return{left:0,top:0,width:336,height:252}}}}
const ids={};for(const id of ['data','scene','backbone','query','profile','condition','method','rgb','heat','pred','gt','map','info','maps','lowRange','lowValue','highRange','highValue','resetThresholds','thresholdStatus'])ids[id]=el(id);ids.data.textContent=payload;
const document={getElementById:id=>ids[id],createElement:()=>el('new')};class Image{set src(v){queueMicrotask(()=>this.onload())}}
const box={document,Image,Map,Promise,JSON,Math,Number,console};vm.createContext(box);
(async()=>{vm.runInContext(script,box);await new Promise(setImmediate);let cases=0;const d=JSON.parse(payload);
const backbones=d.vggt_l22_calibration?['pi3_l31','vggt_l22']:['pi3_l31'];
for(const bb of backbones)for(const n of Object.keys(d.scenes))for(let q=0;q<24;q++)for(const p of ['pre','post'])for(const c of ['cache','nocache'])for(const m of ['max','topk','frame']){ids.backbone.value=bb;ids.scene.value=n;ids.query.value=String(q);ids.profile.value=p;ids.condition.value=c;ids.method.value=m;await vm.runInContext('draw()',box);assert(!ids.info.textContent.includes('undefined'));assert(ids.info.textContent.includes(n));assert(ids.info.textContent.includes('mixed-frame'));assert(ids.info.textContent.includes('Evaluation scope:'));if(n.startsWith('adt'))assert(ids.info.textContent.includes('proxy_only'));cases++}
ids.rgb.onclick({clientX:335.99,clientY:251.99});await new Promise(setImmediate);const n=ids.scene.value,last=d.scenes[n].grid.reduce((a,b)=>a*b)-1;assert(ids.info.textContent.includes('선택 패치 '+last));
for(const s of Object.values(d.scenes))for(const [k,v] of Object.entries(s.best)){if(k.endsWith('best_frame'))assert(v.flat().every(x=>x>=0&&x<10));if(k.endsWith('best_patch'))assert(v.flat().every(x=>x>=0&&x<s.grid[0]*s.grid[1]))}
ids.backbone.value='pi3_l31';await vm.runInContext('draw()',box);
const key=vm.runInContext('methodKey()',box),original=JSON.stringify(d.calibration.thresholds);
ids.lowValue.value='-1';ids.lowValue.input();ids.highRange.value='1';ids.highRange.input();await new Promise(setImmediate);
assert.strictEqual(vm.runInContext('activeThresholds().low',box),-1);
assert.strictEqual(vm.runInContext('activeThresholds().high',box),1);
assert(ids.info.textContent.includes('MANUAL exploratory preview'));
assert.deepStrictEqual(Array.from(vm.runInContext('classifyLive([-.5,0,.9],activeThresholds())',box)),[-1,-1,-1]);
ids.lowValue.value='2';ids.lowValue.input();assert(vm.runInContext('activeThresholds().low < activeThresholds().high',box));
ids.highValue.value='';ids.highValue.input();assert(vm.runInContext('Number.isFinite(activeThresholds().high)',box));
ids.resetThresholds.onclick();await new Promise(setImmediate);
assert.strictEqual(vm.runInContext('activeThresholds().low',box),d.calibration.thresholds[key].low);
assert.strictEqual(vm.runInContext('activeThresholds().high',box),d.calibration.thresholds[key].high);
assert.strictEqual(vm.runInContext('JSON.stringify(D.calibration.thresholds)',box),original);
assert.deepStrictEqual(Array.from(vm.runInContext('classifyLive([.2,.5,.8],{low:.2,high:.8})',box)),[0,-1,1]);
console.log(JSON.stringify({status:'PASS',mock_dom_combinations:cases,patch_click:true,threshold_controls:true,note:'Mock DOM, not native browser rendering'}));})().catch(e=>{console.error(e);process.exit(1)});
