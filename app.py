"""Streamlit interface for the offline RobotSecurity demonstration."""
import numpy as np
import pandas as pd
import streamlit as st
from src.phase3.service import Console, events, NAMES, ACTIONS, OUT
from src.phase3.chart import chart

st.set_page_config(page_title='RobotSecurity · 灵巧手安全检测',layout='wide')
st.html("""<style>
[data-testid=stHeader]{display:none}
.stMainBlockContainer{max-width:1370px;padding:24px 38px 32px}
[data-testid=stVerticalBlockBorderWrapper], [data-testid=stLayoutWrapper]:has(>div[data-testid=stVerticalBlock][style*="border:"]){background:white;border-radius:16px}
[data-testid=stVerticalBlock][style*="border:"]{background:white;border-color:#dae4eb!important}
.st-key-detectbox,.st-key-plotsbox{background:white;border-radius:13px}
.hero{background:linear-gradient(112deg,#102a43,#104855);border-radius:16px;color:#fff;padding:23px 30px;display:flex;align-items:center;justify-content:space-between}
.hero strong{font-size:25px;letter-spacing:.3px}.hero small{color:#a6ded6;font-size:14px}
.hero p{margin:6px 0 0;font-size:14px;color:#d1e4ee}
.cap{display:flex;justify-content:space-between;align-items:center;font-size:16px}
.cap small,.muted{color:#597186;font-weight:400;font-size:13px}
.status{padding:14px 18px;border-radius:12px;margin:0 0 12px}
.stats{display:flex;justify-content:space-between;gap:10px}
.stats b{display:block;font-size:21px;font-variant-numeric:tabular-nums;margin-top:4px}
hr.line{border:0;border-top:1px solid #e2e9ef;margin:9px 0}
</style>
<div class="hero"><div><strong>RobotSecurity　灵巧手传感安全检测</strong>
<p>面向灵巧手抓取任务的多模态传感数据篡改检测与防御方法设计与实现</p></div>
<div style="text-align:right"><small>●　离线仿真　 /　 本地运行</small><p>Phase 7.1　·　56 条测试序列</p></div></div>""")
pages = ['检测工作台','安全日志','实验结果']
page = st.segmented_control('导航',pages,default=pages[0],required=True,label_visibility='collapsed')


@st.cache_resource
def load():
    return Console()


def clear():
    st.session_state.pop('last',None)


def logs(n=None):
    rows = events()[:n]
    if not rows:
        st.info('暂无记录。请在检测工作台运行一次检测。')
        return
    df = pd.DataFrame(rows)
    df['utc'] = pd.to_datetime(df.utc,utc=True).dt.tz_convert('Asia/Shanghai').dt.strftime('%m-%d %H:%M:%S')
    df['method'] = df.method.map(NAMES)
    df['action'] = df.action.map(ACTIONS)
    df['sample'] = df['sample'].map(lambda i:f'S{i:02}')
    df['decision'] = df.decision.map({'normal':'正常','uncertain':'不确定','abnormal':'异常'})
    df = df[['utc','sample','method','score','review','threshold','decision','action','id']]
    df.columns = ['检测时间（北京时间）','样本','算法','风险分数','复核下界','报警阈值','判定','防御动作','事件编号']
    st.dataframe(df,hide_index=True,width='stretch')
    if n is None:
        st.download_button('导出安全日志',df.to_csv(index=False).encode('utf-8-sig'),'security.csv','text/csv')


if page==pages[0]:
    c = load()
    left,right = st.columns([.34,.66],gap='medium')
    with left,st.container(border=True,key='detectbox'):
        st.html('<div class="cap"><b>现场检测</b><small>冻结参数 · 单序列</small></div>')
        i = st.selectbox('测试样本',range(len(c.q)),format_func=lambda k:f'S{k:02}　·　'+('Old' if k<28 else 'Midgap5')+f'　环境 {k//4%7+1}',key='sample',on_change=clear)
        method = st.selectbox('检测算法',list(NAMES),index=2,format_func=NAMES.get,key='method',on_change=clear)
        if st.button('运行检测',type='primary',width='stretch'):
            st.session_state.last = c.detect(i,method)
        last = st.session_state.get('last')
        rule = c.rules[method]
        if last and (last['sample'],last['method'])==(i,method):
            action = last['action']
            color,bg,info = {'pass':('#006c59','#e1f6ee','风险低于复核线，已写入放行区。'),
                             'review':('#8a5103','#fff1cf','分数位于复核区间，暂停放行。'),
                             'quarantine':('#af2941','#ffebef','风险达到报警线，已隔离并记录告警。')}[action]
            score = f"{last['score']:.5f}"
            msg = ACTIONS[action]
            info += '　'+last['id'][:8]
        else:
            color,bg,info,score,msg = '#365970','#eef4fa','选择样本和算法后运行，结果仅用于离线演示。','—','等待检测'
        st.html(f"""<div class="status" style="color:{color};background:{bg}"><b style="font-size:21px">{msg}</b><div style="font-size:13px;margin-top:5px">{info}</div></div>
        <div class="stats"><div><small>风险分数</small><b>{score}</b></div><div><small>复核下界</small><b>{rule['review']:.5f}</b></div><div><small>报警阈值</small><b>{rule['threshold']:.5f}</b></div></div>""")
        st.divider()
        st.html("""<b>系统概览</b><p class="muted">从 Isaac Sim 历史记录提取关节角和五指接触力，检测数值尖峰、时序冻结与跨模态错位。</p>
        <div class="muted">固定阈值检查物理边界，孤立森林识别离群值，多特征融合综合时序、物理和跨模态风险。三种分数的尺度不同。</div>""")
    with right,st.container(border=True,key='plotsbox',gap='xxsmall'):
        st.html(f'<div class="cap"><b>传感信号　S{i:02}</b><small>60 Hz　 /　 180 帧　 /　 3.0 秒</small></div>')
        j = st.selectbox('关节通道',range(29),index=28,format_func=lambda k:f'关节 {k+1:02}　 /　 {c.joints[k]}',label_visibility='collapsed')
        q = c.q[i,:,j]
        plots = [chart('关节角度','rad',c.t,q),chart('关节速度','rad/s · 后向差分估计',c.t,np.diff(q,prepend=q[0])*60),chart('五指末节接触力','N',c.t,c.f[i])]
        for caption,svg in plots:
            st.html(caption)
            st.image(svg,width='stretch')
    st.markdown('**最近安全日志**')
    logs(3)
elif page==pages[1]:
    st.subheader('安全日志')
    st.caption('仅记录工作台的实际调用。每次检测独立保存序列，隔离事件即安全告警，挂起事件等待人工核验。')
    logs()
else:
    st.subheader('历史实验 · Phase 2')
    st.caption('评估种子 20267121　 /　14 条原始仿真轨迹与 42 条受控异常　 /　不包含本次工作台检测')
    df = pd.read_csv(OUT/'metrics.csv')
    table = pd.DataFrame({'算法':df.method.map(NAMES)})
    for k,title in zip(['accuracy','precision','recall','f1','balanced_accuracy','fpr'],['准确率','精确率','召回率','F1','平衡准确率','误报率']):
        table[title] = df[k].map('{:.2%}'.format)
    table['平均耗时 (ms)'] = df.mean_ms.map('{:.3f}'.format)
    st.dataframe(table,hide_index=True,width='stretch')
    figs = sorted((OUT/'figures').glob('*.png'))
    choice = st.radio('历史图表',['性能对比','混淆矩阵','分类检出率','传感曲线','检测耗时'],horizontal=True)
    st.image(str(figs[['性能对比','混淆矩阵','分类检出率','传感曲线','检测耗时'].index(choice)]),width='stretch')
    st.caption('两种场景共用 7 组偏移。单个新评估种子的结果无法证明跨场景稳定性。')
