// Offline QA for staged or extracted V15 replays. No game or network is used.
const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url'),{createHash}=require('node:crypto');
let chromium;
for (const mod of ['playwright','../.release/node_modules/playwright','../../.release/node_modules/playwright']){
  try {chromium=require(mod).chromium;break}catch{}
}
const [folder,proof,output]=process.argv.slice(2);
const file=name=>pathToFileURL(path.resolve(folder,name)).href;
const manifest=JSON.parse(fs.readFileSync(proof,'utf8'));
const errs=[],requests=[],receipts=[];
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--disable-background-networking','--disable-extensions','--no-first-run']});
 try {
  fs.mkdirSync(output,{recursive:true});
  const ctx=await browser.newContext({offline:true,viewport:{width:1380,height:990}});
  ctx.on('request',r=>{if(!/^(file:|data:|blob:)/.test(r.url()))requests.push(r.url().slice(0,120))});
  ctx.on('page',p=>p.on('pageerror',e=>errs.push(e.message)));
  const index=await ctx.newPage();
  await index.goto(file('00_replay_index.html'));
  const links=await index.locator('a').evaluateAll(as=>as.map(a=>a.getAttribute('href')));
  const expected=new Set(['craft_83.html','specialist_highlights.html',...manifest.pages.map(p=>p.file)]);
  assert.deepEqual(new Set(links),expected);
  for(const n of links)assert.ok(fs.existsSync(path.join(folder,n)),n);
  await index.screenshot({path:path.join(output,'index.png'),fullPage:true});
  await index.close();
  for (const m of manifest.pages){
   const p=await ctx.newPage();
   const html=fs.readFileSync(path.join(folder,m.file));
   assert.equal(createHash('sha256').update(html).digest('hex'),m.html_sha256);
   await p.goto(file(m.file));
   assert.deepEqual(errs,[]);
   const get=k=>p.locator('#'+k).textContent();
   const frame=async()=>assert.deepEqual(await p.locator('#frame').evaluate(async e=>{await e.decode();return [e.naturalWidth,e.naturalHeight]}),[m.size,m.size]);
   assert.equal(+await get('tick'),0);assert.match(await get('kind'),/reset/);
   await frame();assert.equal(+await p.locator('#slider').getAttribute('max'),m.frames-1);
   await p.locator('#play').click();await p.waitForFunction(()=>+document.getElementById('tick').textContent>0);
   await p.locator('#play').click();await p.locator('#prev').click();
   const slider=p.locator('#slider');
   await slider.evaluate(el=>{el.value=Math.floor(el.max/2);el.dispatchEvent(new Event('input'))});
   await frame();const mid=+await get('tick');assert(mid>0&&mid<m.ticks);
   await p.keyboard.press('ArrowRight');assert(+await get('tick')>mid);
   await p.keyboard.press('ArrowLeft');assert.equal(+await get('tick'),mid);
   if(m.extras){
    await p.evaluate(()=>jump(T.findIndex((t,n)=>n&&!end.has(t))));
    await frame();assert.equal(await get('action'),'attack');assert.match(await get('kind'),/补帧/);
    for(const k of ['food','life','hand','points','following'])assert.match(await get(k),/—/);
   }
   let found=0;
   for(const [t,kind,title] of m.points){
    const b=p.locator('.event').nth(found);
    assert.equal(+await b.getAttribute('data-tick'),t);
    await b.click();await frame();assert.equal(+await get('tick'),t);
    assert.ok((await get('note')).includes(title));found++;
    if(m.task==='survive_day'&&m.seed===149&&[8879,9633].includes(t)){
      assert.equal(+await slider.inputValue(),t===8879?813:846);
      if(t===8879){
       assert.equal(await get('action'),'eat');assert.match(await get('change'),/肉 2 → 1.*饱食 18 → 20/);
       assert.match(await get('note'),/ate = 1/);
      }else{
       assert.equal(await get('action'),'forward_jump');assert.match(await get('env'),/可见天空 0.*深度 5.*封顶计数 1/);
      }
      await p.locator('#anchors button').filter({hasText:String(t)}).click();
      await frame();assert.equal(+await get('tick'),t);
      await p.mouse.move(1,1);
      await p.screenshot({path:path.join(output,'day149_'+t+'.png'),fullPage:true});
    }
   }
   await p.locator('#go').fill('1');await p.locator('#seek button').click();
   if(+await get('tick')!==1)assert.match(await get('notice'),/未采样/);
   await p.keyboard.press('End');await frame();assert.equal(+await get('tick'),m.ticks);
   assert.equal(await get('following'),'—');assert.equal(await get('kind'),'终局');
   assert.equal(await get('points'),'累计专项分 '+m.score);
   if(m.task==='survive_day'&&m.seed===149)assert.equal(await get('action'),'chop');
   await p.setViewportSize({width:390,height:844});
   assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
   receipts.push({file:m.file,frames:m.frames,verifiedEvents:found,mid,terminal:m.ticks,attackSampleChecked:!!m.extras});
   console.log('PASS',m.file,m.frames,found,m.ticks);
   await p.close();
  }
  for(const n of ['craft_83.html','specialist_highlights.html']){
   const p=await ctx.newPage();await p.goto(file(n));
   if(n.startsWith('craft')){
     assert.equal(await p.locator('#slider').getAttribute('max'),'1704');
     await p.locator('#slider').evaluate(el=>{el.value=1704;el.dispatchEvent(new Event('input'))});
     await p.locator('#frame').evaluate(e=>e.decode());
     assert.equal(+await p.locator('#score').textContent(),100);
   }else assert.ok((await p.locator('body').innerText()).length>100);
   await p.close();
  }
  assert.deepEqual(errs,[]);assert.deepEqual(requests,[]);
  fs.writeFileSync(path.join(output,'macro_qa.json'),JSON.stringify({offline:true,links:links.length,browser:browser.version(),errors:errs,externalRequests:requests,receipts},null,2));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
