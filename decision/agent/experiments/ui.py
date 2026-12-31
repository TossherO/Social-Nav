"""Select one experiment. The normal Agent window owns the worker and live controls."""
import json
from pathlib import Path
from PyQt5.QtCore import Qt,QProcess
from PyQt5 import QtWidgets as W

from .batch import batch,init,missing,catalog_for,shared_root
from .data import load,require,ROOT,save,HERE,digest

STRATEGIES={'full':'完整方法','basic':'直接执行','incremental':'分阶段规划','model_only':'模型自行管理'}


class ExperimentDialog(W.QDialog):
    def __init__(self,root,parent):
        super().__init__(parent)
        self.setWindowTitle('论文实验 · 单场自主执行')
        self.resize(590,350)
        model=parent.model.currentData()
        efforts=[c.currentData() for c in (parent.planning_thinking,parent.execution_thinking,parent.monitor_thinking)]
        seconds=parent.duration.value()
        task_set=digest(load(HERE/'configs/tasks.json'))[:12]
        self.root=root/'-'.join([model,*efforts,str(seconds),task_set])
        if not self.root.exists():
            init(self.root,model=model,efforts=efforts,seconds=seconds)
        self.cfg,self.slots,self.pairs=batch(self.root)
        self.default_root=self.root
        require(not self.cfg['test'] and self.cfg['model']==model and self.cfg['efforts']==efforts and
                self.cfg['budget']['seconds']==seconds,'实验目录与当前模型或时限不匹配')
        self.cards=load(self.root/'review/criteria.json')
        form=W.QFormLayout(self)
        self.group=W.QComboBox()
        self.group.addItems(['R 主实验','B 规划时机','FG 执行管理'])
        self.task=W.QComboBox()
        self.strategy=W.QComboBox()
        for label,widget in [('类别',self.group),('任务',self.task),('策略',self.strategy)]:
            form.addRow(label,widget)
        self.details=W.QLabel()
        self.details.setWordWrap(True)
        form.addRow(self.details)
        self.worker=QProcess(self)
        self.worker.setWorkingDirectory(str(ROOT))
        self.worker.finished.connect(self.departure_finished)
        self.worker.errorOccurred.connect(self.departure_error)
        self.action=None
        self.reset_start=W.QPushButton('重设实验起点')
        self.go_start=W.QPushButton('导航至实验起点')
        self.cancel_return=W.QPushButton('取消返航')
        self.cancel_return.hide()
        self.reset_start.clicked.connect(lambda:self.departure('reset'))
        self.go_start.clicked.connect(lambda:self.departure('return'))
        self.cancel_return.clicked.connect(self.stop_return)
        actions=W.QHBoxLayout()
        for button in (self.reset_start,self.go_start,self.cancel_return):
            button.setAutoDefault(False)
            actions.addWidget(button)
        form.addRow(actions)
        self.departure_status=W.QLabel()
        self.departure_status.setWordWrap(True)
        form.addRow(self.departure_status)
        self.options=W.QListWidget()
        self.options.setMaximumHeight(130)
        self.options.itemSelectionChanged.connect(self.ready)
        form.addRow(self.options)
        self.recording=('rgb' if parent.bag_rgb.isChecked() else 'sensors') if parent.record_bag.isChecked() else 'off'
        form.addRow(W.QLabel(model+' · '+ ' / '.join(efforts)+' · '+str(seconds)+' 秒 · '+
                             dict(rgb='录包含 RGB',sensors='录包不含 RGB',off='不录包')[self.recording]))
        buttons=self.buttons=W.QDialogButtonBox(W.QDialogButtonBox.Cancel)
        self.start=buttons.addButton('确认现场已准备，开始实车实验',W.QDialogButtonBox.AcceptRole)
        self.start.setAutoDefault(False)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.group.currentIndexChanged.connect(self.tasks)
        self.task.currentIndexChanged.connect(self.strategies)
        self.strategy.currentIndexChanged.connect(self.describe)
        self.task.currentIndexChanged.connect(self.departure_status.clear)
        self.tasks()
        for index in range(self.task.count()):
            scene=self.cfg['scenarios'][self.task.itemData(index)['task']]
            if (ROOT/scene['catalog']).resolve()==Path(parent.catalog.text()).resolve():
                self.task.setCurrentIndex(index)
                break

    def tasks(self):
        self.task.clear()
        for pair in self.pairs:
            if pair['comparison']==self.group.currentText().split()[0]:
                self.task.addItem(pair['pair_id']+' · '+self.cards[pair['task']]['title'].split()[-1],pair)

    def strategies(self):
        self.strategy.clear()
        pair=self.task.currentData()
        if pair:
            for role in ('full','control'):
                item=self.slots[pair[role]]
                self.strategy.addItem(STRATEGIES[item['profile']]+'  ('+item['slot_id']+')',item)

    def describe(self):
        item=self.strategy.currentData()
        if not item:
            return
        k=item['task']
        self.root=shared_root(self.default_root,item)
        self.cfg,_,_=batch(self.root)
        sc=self.cfg['scenarios'][k]
        start=sc['start']
        lines=[sc['instruction'].replace('〔共同终点〕',sc['field'].get('endpoint') or '〔共同终点〕'),
               self.cards[k]['operation'],
               '参考起点 x={:.2f} m，y={:.2f} m，朝向 {:.2f} rad'.format(*start) if start else '首次运行自动记录起点']
        self.options.clear()
        self.key=None
        self.valid=False
        self.options.hide()
        if (ROOT/sc['catalog']).resolve()!=Path(self.parent().catalog.text()).resolve():
            lines.append('请在主窗口选择对应楼层及会话。需要 '+sc['catalog'])
        elif missing(self.cfg,k):
            self.key={'R4':'exhibits','R9':'endpoint','R10':'shop_areas'}[k]
            lines.append({'R4':'请选择全部展品区、展板区和混合展区。',
                          'R9':'请选择停车区两条路线的共同终点。',
                          'R10':'请选择所有候选店铺本体，可多选。不要选择门前通道。'}[k])
            try:
                cat=catalog_for(self.cfg,k)
                single=k=='R9'
                self.options.setSelectionMode(W.QAbstractItemView.SingleSelection if single
                                              else W.QAbstractItemView.MultiSelection)
                choices=list(cat.regions.values())
                if single:
                    choices.extend(v for i,v in cat.places.items() if i!='mission_start' and v.get('pose'))
                for v in choices:
                    row=W.QListWidgetItem(v['name'],self.options)
                    row.setData(Qt.UserRole,v['name'] if single else v['region_id'])
                self.options.show()
                self.valid=True
            except (OSError,KeyError,ValueError) as exc:
                lines.append(str(exc))
        else:
            self.valid=True
        if k in ('R4','R10') and not self.key:
            lines.append('已选区域 ID '+', '.join(sc['field'].get('exhibits') or sc['field'].get('shop_areas') or []))
        if self.root!=self.default_root:
            lines.append('复用历史 '+k+' 完整方法的计划与起点。启动前将核对版本和地图。')
        elif item['plan_source']=='shared':
            lines.append('使用共同计划。'+('首次自动规划。' if k.startswith('FG') else '需先完成 '+k+' 完整方法的任务登记。'))
        lines.append('将调用托管模型并允许轮椅自主运动。请确认已定位、停稳、使能并可随时接管。')
        self.details.setText('\n\n'.join(lines))
        self.ready()

    def ready(self):
        idle=self.action is None
        for widget in (self.group,self.task,self.strategy,self.options,self.buttons):
            widget.setEnabled(idle)
        self.start.setEnabled(idle and self.valid and (not self.key or bool(self.options.selectedItems())))
        self.reset_start.setEnabled(idle and self.valid and self.root==self.default_root)
        self.go_start.setEnabled(idle and self.valid and self.cfg['scenarios'][self.strategy.currentData()['task']]['start'] is not None)
        self.cancel_return.setVisible(self.action=='return')

    def departure(self,action):
        if self.action:return
        task=self.strategy.currentData()['task']
        scene=self.cfg['scenarios'][task]
        if action=='reset':
            prompt=f'将当前位置、朝向和最新观测保存为 {task} 的实验起点？共享此题的对照同步更新。原记录保留，但不再参与新起点的配对。此操作不会发车。'
        else:
            prompt=('将自动驶向 '+task+' 的起点并调整朝向（x={:.2f} m，y={:.2f} m，朝向 {:.2f} rad）。'
                    '请确认已定位、停稳、使能并可随时接管。到达后不会自动开始实验。').format(*scene['start'])
        box=W.QMessageBox
        if box.question(self,'实验起点',prompt,box.Yes|box.No,box.No)!=box.Yes:return
        self.action=action
        self.cancel_return.setEnabled(True)
        self.departure_status.setText('正在记录当前位姿与观测…' if action=='reset' else '正在返航，请观察 RViz。必要时在 RViz 取消并退出使能。')
        self.ready()
        self.worker.start(self.parent().worker_python,['-B','-m','decision.agent.experiments','departure',
            str(self.root),'--action',action,'--task',task,'--scene',digest(scene),
            '--runtime-socket',self.parent().socket.text().strip(),'--confirm-live'])

    def stop_return(self):
        if self.action=='return':
            self.worker.closeWriteChannel()
            self.cancel_return.setEnabled(False)
            self.departure_status.setText('正在取消返航，请核对轮椅停稳。')

    def reject(self):
        if self.action:
            self.stop_return()
            return
        super().reject()

    def departure_error(self,error):
        if error==QProcess.FailedToStart:
            self.action=None
            self.departure_status.setText(self.worker.errorString())
            self.ready()

    def departure_finished(self,code,status):
        output=bytes(self.worker.readAllStandardOutput()).decode(errors='replace')
        error=bytes(self.worker.readAllStandardError()).decode(errors='replace')
        self.action=None
        try:
            self.cfg,_,_=batch(self.root)
            self.describe()
            if status!=QProcess.NormalExit:raise ValueError('进程异常退出，请在 RViz 核对目标并确认停车')
            if code:raise ValueError(error.strip()[-500:] or '操作失败')
            self.departure_status.setText(json.loads(output.strip().splitlines()[-1])['message'])
        except (OSError,ValueError,IndexError,KeyError) as exc:
            self.departure_status.setText(str(exc))
            self.ready()

    def arguments(self):
        if self.key:
            import fcntl
            selected=[i.data(Qt.UserRole) for i in self.options.selectedItems()]
            task=self.strategy.currentData()['task']
            runs=self.root/'runs'
            runs.mkdir(exist_ok=True)
            with (runs/'.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                cfg,_,_=batch(self.root)
                field=cfg['scenarios'][task]['field']
                require(not field.get(self.key),'现场选项已更新，请重新打开实验窗口')
                field[self.key]=selected[0] if self.key=='endpoint' else selected
                save(self.root/'batch.json',cfg,replace=True)
        return ['-u','-B','-m','decision.agent.experiments','run-trial',str(self.root),
                '--slot',self.strategy.currentData()['slot_id'],'--backend','live',
                '--runtime-socket',self.parent().socket.text().strip(),'--recording',self.recording,'--confirm-live']
