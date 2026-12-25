"""Start Streamlit first. Writes demo events and browser screenshots."""
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright

out = Path('results/phase3/screenshots')
out.mkdir(parents=True,exist_ok=True)
with sync_playwright() as pw:
    browser = pw.chromium.launch(channel='msedge',headless=True)
    p = browser.new_page(viewport={'width':1480,'height':1170},device_scale_factor=1)
    p.set_default_timeout(9000)
    p.goto('http://127.0.0.1:'+ (sys.argv[1] if len(sys.argv)>1 else '8501'))
    def shot(name):
        p.wait_for_timeout(750)
        assert not p.locator('[data-testid=stException]').count()
        p.screenshot(path=out/(name+'.png'))
        print(name,flush=True)
    def select(index,term):
        box = p.get_by_role('combobox').nth(index)
        box.click()
        p.keyboard.insert_text(term)  # filter list
        p.get_by_text(term, exact=index==1).last.click()
        p.wait_for_timeout(550)
    p.get_by_text('等待检测',exact=True).wait_for()
    p.locator('img').nth(2).wait_for()
    shot('01_home')
    for i,method,action,name in [('S00','固定阈值','正常放行','02_pass'),('S01','孤立森林','异常隔离','03_quarantine'),('S11','多特征融合','挂起核验','04_review')]:
        if i!='S00':
            select(0,i)
        select(1,method)
        p.get_by_text('等待检测',exact=True).wait_for()
        p.get_by_text('运行检测',exact=True).click()
        p.get_by_text(action,exact=True).wait_for()
        shot(name)
    p.get_by_text('安全日志',exact=True).click()
    p.get_by_text('导出安全日志',exact=True).wait_for()
    shot('05_logs')
    p.get_by_text('实验结果',exact=True).click()
    p.get_by_text('历史实验 · Phase 2').wait_for()
    shot('06_history')
    for name in ['混淆矩阵','分类检出率','传感曲线','检测耗时']:
        p.get_by_text(name,exact=True).click()
        p.wait_for_timeout(600)
        assert p.locator('img').last.evaluate('(e)=>e.naturalWidth')>1000
    browser.close()


