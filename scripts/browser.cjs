const { chromium }=require('playwright-core')
const fs=require('node:fs')
async function check(){
 const browser=await chromium.launch({channel:'msedge',headless:true})
 try{
 const p=await browser.newPage({viewport:{width:1240,height:920}})
 await p.goto('http://127.0.0.1:8501')
 const button=p.getByRole('button',{name:'Search documents'})
 await button.click()
 await p.getByText(/recovery.md/).first().waitFor()
 await p.getByText(/successful checkpoint/).first().waitFor()
 fs.mkdirSync('docs',{recursive:true})
 await p.waitForTimeout(700)
 await p.screenshot({path:'docs/knowledge-desk.png'})
 await p.getByRole('textbox').fill('What is the office lunch menu?')
 await button.click()
 await p.getByText("I could not find enough evidence in the indexed documents.",{exact:true}).waitFor()
 await p.goto('about:blank')
 await p.waitForTimeout(700)
 await p.close()
 console.log('Edge: answer, source and refusal verified')
 }finally{await browser.close()}
}
check().catch(e=>{console.error(e);process.exitCode=1})
