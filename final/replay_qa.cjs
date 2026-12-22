const { chromium } = require('../.release/node_modules/playwright');
const { pathToFileURL } = require('node:url');
const assert = require('node:assert/strict');
const fs = require('node:fs');
(async()=>{
 const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--disable-background-networking','--disable-extensions','--no-first-run']});
 const out='Minecraft_V15/evidence/agent1/';
 try {
  const page=await browser.newPage({viewport:{width:1320,height:960},offline:true});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  const receipts=[];
  for (const name of ['craft_83','specialist_highlights']) {
   await page.goto(pathToFileURL('Minecraft_V15/results/replay/'+name+'.html').href);
   if(name==='craft_83'){
    assert.equal(await page.locator('#slider').getAttribute('max'),'1704');
    for(const tick of [0,400,1648,1656,1680,1688,1704]){
     await page.locator('#slider').evaluate((el,t)=>{el.value=t;el.dispatchEvent(new Event('input'))},tick);
     await page.locator('#frame').evaluate(el=>el.decode());
     const values=await page.evaluate(()=>Object.fromEntries(['tick','life','macro','food','score'].map(k=>[k,document.getElementById(k).textContent])));
     assert.equal(+values.tick,tick);
     receipts.push(values);
    }
    assert.equal(+receipts.at(-1).score,100);
    await page.screenshot({path:out+'craft_83.png',fullPage:true});
    await page.keyboard.press('ArrowLeft');
    assert.equal(+(await page.locator('#tick').textContent()),1703);
   } else {
    assert.ok((await page.locator('body').innerText()).length>100);
   }
  }
  assert.deepEqual(errors,[]);
  fs.writeFileSync(out+'replay_check.json',JSON.stringify(receipts,null,2));
  console.log(receipts);
 } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
