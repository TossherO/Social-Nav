"""Qt operator front end. All business operations go through the same CLI worker."""
import json
from pathlib import Path
import sys

from PyQt5 import QtCore, QtWidgets as W
from .data import ROOT,load,require


def worker_args(op,root,purpose,slot='',socket='',plan='',file='',attempt='',reason='',samples='',backup=False):
    test=purpose=='test'
    args=['-B','-m','decision.agent.experiments',op,str(root)]
    if op=='init-batch':
        return args+(['--test'] if test else [])+(['--b7'] if backup else [])
    if op in ('preflight','plan-import','run-trial') or op=='plan-export' and not attempt:
        args+=['--purpose',purpose,'--backend','mock' if test else 'live','--slot',slot]
        if plan and op!='plan-export':
            args+=['--plan',plan]
    if op=='plan-export':
        args+=['--run-id',attempt] if attempt else ['--only']
    if op=='run-trial' and not test:
        require(socket,'请选择实机控制 socket')
        args+=['--runtime-socket',socket,'--confirm-live']
        if purpose=='supplement':
            args+=['--attempt-of',attempt,'--reason',reason]
    if op=='evaluate-plans' or op=='plan-export' and not attempt:
        args+=['--model-backend','mock' if test else 'hosted']
        if samples and op=='evaluate-plans':
            args+=['--samples',*samples.split()]
    if op.startswith('review-'):
        require(file,'请填写复核文件路径')
        args+=[file]
    return args


class ExperimentDialog(W.QDialog):
    def __init__(self,root,python,socket='',parent=None):
        super().__init__(parent)
        self.setWindowTitle('导航实验与证据复核')
        self.resize(1030,810)
        self.python=python
        self.job=QtCore.QProcess(self)
        self.job.setWorkingDirectory(str(ROOT))
        self.job.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.job.readyReadStandardOutput.connect(self.receive)
        self.job.finished.connect(self.done)
        self.job.errorOccurred.connect(lambda _: self.log.appendPlainText(self.job.errorString()))
        box=W.QVBoxLayout(self)
        form=W.QFormLayout()
        box.addLayout(form)
        def field(label,text=''):
            edit=W.QLineEdit(text)
            form.addRow(label,edit)
            return edit
        def choices(label,items):
            combo=W.QComboBox()
            combo.addItems(items)
            form.addRow(label,combo)
            return combo
        self.root=field('新建或已有批次的目录',str(root))
        self.purpose=choices('用途',['test','pilot','formal','supplement'])
        self.group=choices('实验',['R 主实验','B 规划时机','FG 执行管理','C 离线校验'])
        self.slot=choices('试次与策略',[])
        self.socket=field('实机 socket',socket)
        self.plan=field('共同计划文件（留空时自动查找）')
        self.attempt=field('来源场次号（计划导出或补采）')
        self.reason=field('补采原因')
        self.file=field('复核表 JSON 路径')
        self.samples=field('C 样本编号，空格隔开，默认全部')
        self.backup=W.QCheckBox('新批次用 B7 替代 B3')
        box.addWidget(self.backup)
        self.details=W.QPlainTextEdit()
        self.details.setReadOnly(True)
        box.addWidget(self.details)
        grid=W.QGridLayout()
        box.addLayout(grid)
        self.buttons={}
        for i,(label,op) in enumerate([('创建批次','init-batch'),('刷新列表','refresh'),('预检','preflight'),
              ('导出或仅生成计划','plan-export'),('检查装载','plan-import'),('运行单场','run-trial'),
              ('冻结 C 候选','freeze-samples'),('评测或续跑 C','evaluate-plans'),('导出待审','review-export'),
              ('导入复核','review-import'),('重新汇总','summarize')]):
            btn=W.QPushButton(label)
            btn.clicked.connect(lambda checked=False,name=op:self.launch(name))
            grid.addWidget(btn,i//4,i%4)
            self.buttons[op]=btn
        self.text=W.QLineEdit()
        self.text.setPlaceholderText('事实标记与用户答复使用不同按钮。标记不会交给模型。')
        box.addWidget(self.text)
        self.controls=W.QWidget()
        row=W.QHBoxLayout(self.controls)
        for label,cmd in [('标记现场','mark'),('用户答复','answer'),('继续口令','continue'),
                          ('暂停','pause'),('恢复','resume'),('取消任务','cancel')]:
            b=W.QPushButton(label)
            b.clicked.connect(lambda checked=False,c=cmd:self.send(c))
            row.addWidget(b)
        box.addWidget(self.controls)
        self.log=W.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(1000)
        box.addWidget(self.log,2)
        self.slot.currentIndexChanged.connect(self.describe)
        self.group.currentIndexChanged.connect(self.refresh)
        self.root.editingFinished.connect(self.refresh)
        self.refresh()

    def refresh(self,*_):
        self.slot.clear()
        offline=self.group.currentIndex()==3
        self.controls.setVisible(not offline)
        for name in ('run-trial','preflight','plan-export','plan-import'):
            self.buttons[name].setVisible(not offline)
        for name in ('freeze-samples','evaluate-plans'):
            self.buttons[name].setVisible(offline)
        self.socket.setEnabled(not offline)
        try:
            p=Path(self.root.text())
            schedule=load(p/'manifest/schedule.json')
            group=self.group.currentText().split()[0]
            self.settings=load(p/'batch.json')
            self.cards=load(p/'review/criteria.json')
            allowed={pair[role] for pair in schedule['pairs'] if pair['comparison']==group for role in ('full','control')}
            self.runs={}
            for path in sorted((p/'runs').glob('*/run.json')):
                info=load(path)
                summary=path.with_name('summary.json')
                status=load(summary)['status'] if summary.exists() else '未结束或缺失'
                self.runs.setdefault(info['slot_id'],[]).append([path.parent.name,status,info['purpose']])
            for item in schedule['slots']:
                if item['slot_id'] in allowed:
                    self.slot.addItem(item['slot_id'],item)
            if offline:
                self.details.setPlainText('仅离线评测。核对候选后冻结。\n'+str(p/'offline/samples.json'))
        except (OSError,ValueError,KeyError) as exc:
            self.details.setPlainText('请创建或选择有效批次。'+str(exc))

    def describe(self,*_):
        item=self.slot.currentData()
        if item:
            k=item['task']
            self.details.setPlainText(json.dumps(dict(slot=item,scene=self.settings['scenarios'][k],
                 operator=self.cards[k]['operation'],attempts=self.runs.get(item['slot_id'],[])),
                 ensure_ascii=False,indent=2))

    def launch(self,op):
        if op=='refresh':
            self.refresh()
            return
        if self.job.state()!=QtCore.QProcess.NotRunning:
            return
        try:
            root=Path(self.root.text()).expanduser().resolve()
            args=worker_args(op,root,self.purpose.currentText(),self.slot.currentText(),self.socket.text(),
                               self.plan.text(),self.file.text(),self.attempt.text(),self.reason.text(),
                               self.samples.text(),self.backup.isChecked())
            if '--confirm-live' in args or 'hosted' in args:
                warning=('本场将使用实车，请确认预检、控制权和现场准备。' if '--confirm-live' in args
                         else '将调用真实模型，可能产生费用。')
                if W.QMessageBox.question(self,'确认执行',warning+'\n'+' '.join(args),W.QMessageBox.Yes|W.QMessageBox.No,
                                          W.QMessageBox.No)!=W.QMessageBox.Yes:
                    return
            self.log.appendPlainText(' '.join(args))
            self.active=op
            self.group.setEnabled(False)
            self.job.start(self.python,['-u',*args])
        except ValueError as exc:
            self.log.appendPlainText(str(exc))

    def send(self,cmd):
        if self.job.state()!=QtCore.QProcess.Running or self.active!='run-trial':
            return
        if cmd in ('mark','answer'):
            cmd+=' '+self.text.text().strip().replace('\n',' ')
        self.job.write((cmd+'\n').encode())

    def receive(self):
        self.log.appendPlainText(bytes(self.job.readAllStandardOutput()).decode(errors='replace').strip())

    def done(self,code,*_):
        self.log.appendPlainText('退出码 '+str(code))
        self.group.setEnabled(True)
        self.refresh()

    def reject(self):
        if self.job.state()==QtCore.QProcess.NotRunning:
            super().reject()
        else:
            self.log.appendPlainText('工作进程运行中，请先取消任务或等待结束。')


def open_window(root):
    app=W.QApplication.instance() or W.QApplication(sys.argv[:1])
    dialog=ExperimentDialog(root,sys.executable)
    dialog.exec_()
    return dict(closed=True)
