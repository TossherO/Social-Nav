"""Local GUI for manual, autonomous and replay Agent sessions."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import uuid

from PyQt5 import QtCore, QtGui, QtWidgets
import yaml
from . import ROOT, floor_files
from .core.model_settings import DEFAULT_MODEL, MODEL_EFFORTS, default_efforts, validate_effort
from .ui_data import ContextTimeline,blockage_text,connect_readonly,display_value,event_detail,event_summary,format_event_detail,goal_requirements,poll_session,request_context,select_detail

STATUS={'ready':'准备决策','waiting_navigation':'等待人工驾驶和自动到达检查','waiting_observation':'等待新观察',
        'waiting_seating':'正在选择停靠位或补充观测点',
        'waiting_monitor':'等待任务监控触发','waiting_passage':'人工通行交接',
        'waiting_user':'等待用户继续','needs_clarification':'等待用户答复','paused':'已暂停',
        'stopping':'正在结束任务','cancelled':'已取消','succeeded':'已完成','partial':'部分完成','failed':'未完成',
        'idle':'空闲','running':'进行中',
        'blocked':'受阻','refused':'未接收','pending':'待执行','completed':'已完成','skipped':'已跳过'}
OPERATION_EVENTS={'manual_goal_evidence_wait_started':'等待到达证据',
    'assisted_passage_ready_for_operator':'等待操作者通行',
    'assisted_passage_completed':'人工通行子任务已完成',
    'manual_goal_evidence_wait_finished':'到达证据等待结果',
    'manual_goal_evidence_refresh_failed':'到达证据读取失败',
    'manual_goal_evidence_unproven':'到达证据不足',
    'manual_arrival_invalidated':'到达证据失效','manual_arrival_recovered':'到达证据恢复',
    'manual_reference_status':'参考路径预览','manual_reference_region_conflict':'绕行路径冲突','manual_route_progress':'路线进度',
    'api_input_rejected':'模型输入超过估算限制',
    'operator_command':'操作结果','subtask_skipped':'子任务已跳过','registered_task_imported':'复用历史登记','task_monitor_event':'任务复核触发','navigation_context_lost':'定位或地图变化',
    'navigation_association_waiting':'等待同图重新关联','navigation_association_recovered':'同图关联已恢复',
    'task_connection_lost':'连接中断','model_failed':'模型错误','model_action_missing':'模型未调用工具',
    'model_protocol_rejected':'模型格式错误','conversation_trimmed':'上下文裁剪','route_repeated_refusal':'路线重复被拒绝',
    'navigation_repeated_refusal':'导航目标重复被拒绝',
    'navigation_blocked':'导航受阻','navigation_unblocked':'导航受阻解除','route_attempt_retired':'原路线已撤销',
    'agent_run_finished':'会话结束'}
MONITOR_TRIGGER_LABELS={'navigation_state_changed':'导航状态变化','operator_review_requested':'用户请求复核',
    'semantic_review_due':'周期复核','region_entered':'进入区域','no_measured_progress':'暂无测量进展',
    'distance_progress':'行驶距离','rotation_progress':'转角','stopped_duration':'持续停稳','monitor_timeout':'等待超时',
    'conditional_review_due':'条件式持续复核'}
MONITOR_REVIEW_LABELS={'satisfied':'已满足','partly_satisfied':'部分满足','not_satisfied':'未满足','unknown':'证据不足'}


def update_readonly_text(widget, text):
    """Refresh changing status without moving a reader's viewport or selection."""
    if widget.toPlainText()==text:return
    vertical=widget.verticalScrollBar().value()
    horizontal=widget.horizontalScrollBar().value()
    cursor=widget.textCursor()
    anchor,position=cursor.anchor(),cursor.position()
    widget.setPlainText(text)
    cursor=widget.textCursor()
    last=max(0,widget.document().characterCount()-1)
    cursor.setPosition(min(anchor,last))
    cursor.setPosition(min(position,last),QtGui.QTextCursor.KeepAnchor)
    widget.setTextCursor(cursor)
    widget.verticalScrollBar().setValue(vertical)
    widget.horizontalScrollBar().setValue(horizontal)


def message_label(message):
    roles={'system':('系统提示','#7755aa'),'user':('用户 / 状态','#2673b8'),
           'assistant':('模型输出','#b34838'),'tool':('工具输出','#118166')}
    label,color=roles.get(message['role'],(message['role'],'#566276'))
    if message['role']=='system':
        if '任务登记阶段' in message['summary']:label+=' · 登记阶段'
        elif '导航 Agent' in message['summary']:label+=' · 导航阶段'
    return label,color
class SessionReader(QtCore.QThread):
    update=QtCore.pyqtSignal(object,object)
    error=QtCore.pyqtSignal(str)

    def __init__(self,path):
        super().__init__();self.path=Path(path)

    def run(self):
        cursor=0;db=None;last_error=None
        try:
            while not self.isInterruptionRequested():
                if db is None and not self.path.is_file():
                    self.msleep(300);continue
                try:
                    if db is None:db=connect_readonly(self.path)
                    state,events=poll_session(db,cursor)
                    if events:cursor=events[-1]['seq']
                    self.update.emit(state,events)
                    last_error=None
                except (sqlite3.Error,ValueError,OSError) as error:
                    message=type(error).__name__+': '+str(error)[:160]
                    if message!=last_error:self.error.emit(message);last_error=message
                    if db is not None:db.close();db=None
                self.msleep(300)
        finally:
            if db is not None:db.close()


class DetailReader(QtCore.QThread):
    ready=QtCore.pyqtSignal(str,object,object)
    error=QtCore.pyqtSignal(str)

    def __init__(self,path,seq):
        super().__init__();self.path=path;self.seq=seq

    def run(self):
        try:
            db=connect_readonly(self.path)
            try:kind,value,images=event_detail(db,self.seq)
            finally:db.close()
            self.ready.emit(kind,value,images)
        except (sqlite3.Error,ValueError,OSError,TypeError) as error:
            self.error.emit(type(error).__name__+': '+str(error)[:160])


class ClickableImage(QtWidgets.QLabel):
    doubleClicked=QtCore.pyqtSignal()

    def mouseDoubleClickEvent(self,event):
        if event.button()==QtCore.Qt.LeftButton:self.doubleClicked.emit()
        else:super().mouseDoubleClickEvent(event)


class ImageView(QtWidgets.QGraphicsView):
    def __init__(self,pixmap,parent=None):
        super().__init__(parent)
        self.image_scene=QtWidgets.QGraphicsScene(self);self.setScene(self.image_scene)
        self.image_item=self.image_scene.addPixmap(pixmap)
        self.setSceneRect(self.image_item.boundingRect())
        self.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)

    def zoom(self,factor):
        scale=self.transform().m11()*factor
        if .01 <= scale <= 32:self.scale(factor,factor)

    def fit_image(self):
        if not self.image_item.pixmap().isNull():
            self.fitInView(self.image_item,QtCore.Qt.KeepAspectRatio)

    def wheelEvent(self,event):
        if event.angleDelta().y():
            self.zoom(1.25 if event.angleDelta().y()>0 else .8);event.accept()
        else:super().wheelEvent(event)


class ImageDialog(QtWidgets.QDialog):
    def __init__(self,pixmap,title,parent=None):
        super().__init__(parent);self.setWindowTitle(title);self.resize(1100,800)
        layout=QtWidgets.QVBoxLayout(self);controls=QtWidgets.QHBoxLayout();layout.addLayout(controls)
        self.view=ImageView(pixmap,self)
        for text,action in [('放大',lambda:self.view.zoom(1.25)),('缩小',lambda:self.view.zoom(.8)),
                            ('适应窗口',self.view.fit_image),('原始大小',self.view.resetTransform)]:
            button=QtWidgets.QPushButton(text);button.clicked.connect(action);controls.addWidget(button)
        controls.addWidget(QtWidgets.QLabel('滚轮缩放，按住左键拖动图片。'),1)
        layout.addWidget(self.view,1)
        self._first_show=True

    def showEvent(self,event):
        super().showEvent(event)
        if self._first_show:
            self._first_show=False;QtCore.QTimer.singleShot(0,self.view.fit_image)


class DetailDialog(QtWidgets.QDialog):
    def __init__(self,kind,value,images,parent=None,image_index=0,message_only=False):
        super().__init__(parent);self.setWindowTitle('事件详情 · '+kind);self.resize(1000,700)
        layout=QtWidgets.QVBoxLayout(self)
        if kind=='api_request':
            description=('这是该次模型请求中的所选消息及其图片。' if message_only else '这是该次模型请求的全部消息及图片。')
            notice=QtWidgets.QLabel(description+'内部标识已隐藏；图像来自请求当时，不代表当前画面。')
            notice.setWordWrap(True);notice.setSizePolicy(QtWidgets.QSizePolicy.Preferred,QtWidgets.QSizePolicy.Fixed)
            layout.addWidget(notice,0)
        split=QtWidgets.QSplitter();layout.addWidget(split,1)
        text=QtWidgets.QPlainTextEdit();text.setReadOnly(True)
        text.setPlainText(json.dumps(display_value(value),ensure_ascii=False,indent=2));split.addWidget(text)
        if images:
            panel=QtWidgets.QWidget();right=QtWidgets.QVBoxLayout(panel)
            choices=QtWidgets.QListWidget();picture=ClickableImage('选择输入图像');picture.setAlignment(QtCore.Qt.AlignCenter)
            picture.setMinimumSize(320,240);picture.setWordWrap(True)
            right.addWidget(choices);right.addWidget(picture,1)
            zoom_button=QtWidgets.QPushButton('放大查看选中图片');zoom_button.setEnabled(False);right.addWidget(zoom_button)
            for name,_ in images:choices.addItem(name)
            def show(row):
                if row<0:zoom_button.setEnabled(False);return
                pix=QtGui.QPixmap()
                if images[row][1] is not None:pix.loadFromData(images[row][1])
                zoom_button.setEnabled(not pix.isNull())
                if pix.isNull():picture.setText('无法解码该图像');return
                picture.setPixmap(pix.scaled(560,480,QtCore.Qt.KeepAspectRatio,QtCore.Qt.SmoothTransformation))
            def open_image():
                row=choices.currentRow()
                if row<0 or images[row][1] is None:return
                pix=QtGui.QPixmap();pix.loadFromData(images[row][1])
                if not pix.isNull():ImageDialog(pix,images[row][0],self).exec_()
            zoom_button.clicked.connect(open_image);picture.doubleClicked.connect(open_image)
            choices.itemDoubleClicked.connect(lambda _item:open_image())
            choices.currentRowChanged.connect(show);choices.setCurrentRow(min(max(image_index,0),len(images)-1));split.addWidget(panel)


def latest_test_directory(execute):
    base=ROOT/'outputs/decision'
    candidates=list((base/'agent').glob(('live_ui_' if execute else 'manual_ui_')+'*/session.sqlite'))
    if execute:
        candidates.extend((base/'experiments').glob('*/runs/*/run.json'))
    try:
        return max(candidates,key=lambda p:p.stat().st_mtime_ns).parent if candidates else None
    except OSError:
        return None


def saved_recording(folder):
    """Only the last revision of this run can be removed, even after deletion."""
    if folder is None:return None
    files=folder.glob('bag_recording_*.json')
    path=max((p for p in files if p.stem.split('_')[-1].isdigit()),
             key=lambda p:int(p.stem.split('_')[-1]),default=None)
    if not path:return None
    state=json.loads(path.read_text())
    if not isinstance(state,dict):raise ValueError('录包状态文件无效')
    if state.get('status') not in ('saved','needs_review'):return state,None
    bag=Path(state['bag'])
    report=bag.with_name('capture.json')
    root=folder/'bags' if folder.parent.name=='runs' else Path.home()/'rosbag'
    if (bag.name!='navigation.bag' or '..' in bag.parts or bag.parent.parent!=root or not bag.parent.name.startswith('navigation_')
            or str(report)!=state.get('capture_report') or any(p.resolve()!=p for p in (path,bag,report))):
        raise ValueError('录包路径与当前会话不匹配')
    if not bag.exists():return dict(state,status='missing'),None
    info=json.loads(report.read_text())
    stat=bag.stat()
    if (not isinstance(info,dict) or info.get('note')!='Agent session: '+str(folder)
            or info.get('bag')!=str(bag) or info.get('size_bytes')!=stat.st_size
            or info.get('status')!=state['status'] or not bag.is_file() or bag.with_suffix('.bag.active').exists()):
        raise ValueError('录包文件与采集报告不一致')
    return state,(bag,stat.st_size,stat.st_dev,stat.st_ino,stat.st_mtime_ns)


class ManualWindow(QtWidgets.QMainWindow):
    def __init__(self, socket='', catalog='', duration=1200, floor='', replay=False, auto_follow=False,
                 auto_follow_single_person=False, execute=False, worker_python=None):
        super().__init__()
        self.replay=replay
        self.execute=execute
        self.worker_python=worker_python or sys.executable
        self.experiment=False
        self.recording_dir=None if replay else latest_test_directory(execute)
        if execute:self.menuBar().addAction('论文实验', self.show_experiments)
        self.mode='bag 影子回放' if replay else '自主执行' if execute else '人工驾驶'
        self.setWindowTitle('Social-Nav · Agent '+self.mode);self.resize(1380,900)
        self.auto_follow=auto_follow
        self.auto_follow_single_person=auto_follow_single_person
        self.process=QtCore.QProcess(self);self.process.setWorkingDirectory(str(ROOT))
        self.process.readyReadStandardOutput.connect(self.read_stdout)
        self.process.readyReadStandardError.connect(self.read_stderr)
        self.process.finished.connect(self.process_finished)
        self.process.errorOccurred.connect(self.process_error)
        self.buffer=b'';self.reader=None;self.detail_reader=None;self.session_path=None;self.last_error=''
        self.task_failure=None
        self.state=None;self.status=None;self.status_received=0.;self.pending={};self.target=None
        self.annotation_names={}
        self.timeline=ContextTimeline();self.timeline_items=[];self.active_tools=[];self.detail_selection=None
        self.transient_requests={};self.transient_calls={};self.transient_items=[];self.transient_seq=0;self.transient_dialogs=[]
        self.latest_request_seq=None
        self.reuse_plan=None;self.reuse_path=None
        self._build(socket,catalog,duration,floor)
        self.timer=QtCore.QTimer(self);self.timer.timeout.connect(self.refresh_status);self.timer.start(500)

    def _build(self,socket,catalog,duration,floor):
        central=QtWidgets.QWidget();self.setCentralWidget(central);outer=QtWidgets.QVBoxLayout(central)
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #f4f6fa; color: #243047; font-size: 13px; }
            QLineEdit, QSpinBox, QTreeWidget, QPlainTextEdit, QListWidget {
                background: white; border: 1px solid #d8dfeb; border-radius: 5px; padding: 4px;
            }
            QPushButton { background: #e8eef9; border: 1px solid #cbd8ed; border-radius: 5px; padding: 6px 10px; }
            QPushButton:hover { background: #d7e5fb; }
            QPushButton:disabled { color: #9ca7b8; background: #f0f2f6; }
            QHeaderView::section { background: #e9eef6; border: 0; padding: 6px; font-weight: bold; }
        """)
        self.banner=QtWidgets.QLabel('bag 回放 · 仅生成影子建议，录制运动不是算法执行反馈' if self.replay else
                                     '自主执行 · 先在 RViz 确认定位并人工使能，开始任务后轮椅可自主运动' if self.execute else
                                     '人工驾驶 · 观察会话不连接底盘 · 任务取消不会让手柄停车')
        self.banner.setStyleSheet('font-weight:bold;color:#8a4b00;padding:6px;background:#fff3d4')
        outer.addWidget(self.banner)
        self.settings_toggle=QtWidgets.QToolButton();self.settings_toggle.setCheckable(True);self.settings_toggle.setChecked(True)
        self.settings_toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.settings_toggle.setArrowType(QtCore.Qt.DownArrow);self.settings_toggle.setText('收起会话设置')
        outer.addWidget(self.settings_toggle,0,QtCore.Qt.AlignLeft)
        self.settings_panel=QtWidgets.QWidget();form=QtWidgets.QGridLayout(self.settings_panel)
        form.setContentsMargins(0,0,0,0);outer.addWidget(self.settings_panel)
        self.settings_toggle.toggled.connect(self.toggle_settings)
        self.socket=QtWidgets.QLineEdit(socket);self.catalog=QtWidgets.QLineEdit(catalog)
        self.floor=QtWidgets.QComboBox()
        self.floor.addItem('手动选择语义标注','')
        self.floor.addItem('一楼（室内外）','floor1');self.floor.addItem('二楼','floor2')
        self.floor.currentIndexChanged.connect(self.select_floor)
        self.cross_floor=QtWidgets.QCheckBox('跨楼层任务')
        if self.replay:self.cross_floor.setVisible(False)
        self.record_bag=QtWidgets.QCheckBox('任务执行时自动录制传感器 bag')
        self.record_bag.setToolTip('任务登记后开始录制导航原始话题；任务结束后自动关闭并检查 bag。')
        self.bag_rgb=QtWidgets.QCheckBox('包含 RGB (10 Hz)')
        self.bag_rgb.setChecked(True)
        self.bag_rgb.setEnabled(False)
        self.bag_rgb.setToolTip('仅控制 bag 内是否保存前视图像，不改变实时相机和模型输入。')
        self.record_bag.toggled.connect(self.bag_rgb.setEnabled)
        if self.replay:
            self.record_bag.hide()
            self.bag_rgb.hide()
        self.model = QtWidgets.QComboBox()
        for model_name in MODEL_EFFORTS:
            self.model.addItem(model_name, model_name)
        self.model.setCurrentIndex(self.model.findData(DEFAULT_MODEL))
        self.planning_thinking = QtWidgets.QComboBox()
        self.execution_thinking = QtWidgets.QComboBox()
        self.monitor_thinking = QtWidgets.QComboBox()
        self.planning_thinking.setToolTip('任务登记、分解和澄清时使用的思考强度。')
        self.execution_thinking.setToolTip('子任务的执行决策使用的思考强度。')
        self.monitor_thinking.setToolTip('任务监控和复核时使用的思考强度。')
        self.model.currentIndexChanged.connect(self.update_model_efforts)
        self.update_model_efforts()
        self.instruction=QtWidgets.QLineEdit();self.instruction.setPlaceholderText('输入长程任务，例如：先到停靠点1，再绕圆形区域一圈')
        self.duration=QtWidgets.QSpinBox();self.duration.setRange(1,86400);self.duration.setValue(duration);self.duration.setSuffix(' 秒')
        self.start_button=QtWidgets.QPushButton('开始新任务');self.start_button.clicked.connect(self.start_task)
        self.history_button=QtWidgets.QPushButton('打开历史会话');self.history_button.clicked.connect(self.open_history)
        self.reuse_label=QtWidgets.QLabel('未选择历史任务');self.reuse_label.setWordWrap(True)
        self.reuse_button=QtWidgets.QPushButton('选择历史任务');self.reuse_button.clicked.connect(self.choose_reuse)
        self.reuse_clear=QtWidgets.QPushButton('取消复用');self.reuse_clear.clicked.connect(self.clear_reuse)
        if self.replay and self.auto_follow:self.reuse_label.setText('启动后 Agent 将确认本次跟随人物')
        self.browse_buttons=[]
        for row,(label,edit) in enumerate((('导航 socket' if self.execute else '观察 socket',self.socket),('语义标注',self.catalog))):
            form.addWidget(QtWidgets.QLabel(label),row,0);form.addWidget(edit,row,1)
            browse=QtWidgets.QPushButton('选择会话目录' if row==0 else '选择文件')
            if row==0:browse.clicked.connect(self.choose_observation)
            else:browse.clicked.connect(lambda _=False,e=edit:self.choose_file(e))
            form.addWidget(browse,row,2);self.browse_buttons.append(browse)
        form.addWidget(QtWidgets.QLabel('任务'),2,0);form.addWidget(self.instruction,2,1)
        form.addWidget(self.duration,2,2);form.addWidget(self.start_button,0,3);form.addWidget(self.history_button,1,3)
        form.addWidget(QtWidgets.QLabel('楼层预设'),3,0);form.addWidget(self.floor,3,1)
        form.addWidget(self.cross_floor,3,2)
        model_settings = QtWidgets.QHBoxLayout()
        model_settings.addWidget(self.model)
        for label, combo in (('登记', self.planning_thinking), ('执行', self.execution_thinking),
                             ('监控', self.monitor_thinking)):
            stage = QtWidgets.QLabel(label)
            stage.setBuddy(combo)
            model_settings.addWidget(stage)
            model_settings.addWidget(combo)
        model_settings.addStretch()
        model_label = QtWidgets.QLabel('模型与思考强度')
        model_label.setBuddy(self.model)
        form.addWidget(model_label, 4, 0)
        form.addLayout(model_settings, 4, 1, 1, 3)
        form.addWidget(QtWidgets.QLabel('历史任务'),5,0);form.addWidget(self.reuse_label,5,1)
        form.addWidget(self.reuse_button,5,2);form.addWidget(self.reuse_clear,5,3)
        self.t3_selection=QtWidgets.QComboBox()
        for title,mode in [('T3 自动选点','auto'),('T3 人工辅助（模型提供建议）','assisted'),('T3 纯人工选点','manual')]:
            self.t3_selection.addItem(title,mode)
        self.t3_selection.setToolTip('手选最终停靠位后，到位并停稳即完成。自动选点和采用模型建议仍由 Agent 复核。')
        self.t3_selection.setVisible(not self.replay)
        form.addWidget(self.t3_selection,6,0)
        form.addWidget(self.record_bag,6,1,1,2)
        form.addWidget(self.bag_rgb,6,3)
        outer.addWidget(QtWidgets.QLabel('任务、地图、实时状态和 RGB 可能发送至已配置的托管模型服务。'))
        self.status_label=QtWidgets.QPlainTextEdit('未连接');self.status_label.setReadOnly(True)
        self.status_label.setFixedHeight(self.status_label.fontMetrics().lineSpacing()*2+14)
        self.status_label.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded);outer.addWidget(self.status_label)
        self.recording_label=QtWidgets.QLineEdit('自动录包：未启用');self.recording_label.setReadOnly(True)
        self.delete_bag=QtWidgets.QPushButton('删除上次录包')
        self.delete_bag.setToolTip('只删除上次测试的 navigation.bag，保留对话、日志和采集报告。')
        self.delete_bag.clicked.connect(self.remove_recording)
        row=QtWidgets.QHBoxLayout()
        for widget in (self.recording_label,self.delete_bag):
            widget.setVisible(not self.replay);row.addWidget(widget)
        outer.addLayout(row)
        split=QtWidgets.QSplitter();outer.addWidget(split,1)
        left=QtWidgets.QWidget();left.setMinimumWidth(380);left_layout=QtWidgets.QVBoxLayout(left)
        left_layout.addWidget(QtWidgets.QLabel('任务与进度'))
        self.current_task=QtWidgets.QLabel('当前任务：无');self.current_task.setWordWrap(True);left_layout.addWidget(self.current_task)
        self.left_sections=QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.left_sections.setChildrenCollapsible(False);self.left_sections.setHandleWidth(7)
        left_layout.addWidget(self.left_sections,1)
        goals_panel=QtWidgets.QWidget();goals_layout=QtWidgets.QVBoxLayout(goals_panel)
        goals_layout.setContentsMargins(0,0,0,0)
        self.goals=QtWidgets.QTreeWidget();self.goals.setHeaderLabels(['子任务与要求','状态'])
        self.goals.header().setSectionResizeMode(0,QtWidgets.QHeaderView.Stretch)
        self.goals.header().setSectionResizeMode(1,QtWidgets.QHeaderView.ResizeToContents)
        self.goals.setWordWrap(True);self.goals.setTextElideMode(QtCore.Qt.ElideNone);self.goals.setMinimumHeight(65)
        goals_layout.addWidget(self.goals,1)
        self.goals.itemSelectionChanged.connect(self.show_goal_requirements)
        self.goal_details=QtWidgets.QPlainTextEdit('选择子任务查看完整要求');self.goal_details.setReadOnly(True)
        self.goal_details.setFixedHeight(self.goal_details.fontMetrics().lineSpacing()*4+14)
        goals_layout.addWidget(self.goal_details)
        self.left_sections.addWidget(goals_panel)
        monitor_panel=QtWidgets.QWidget();monitor_layout=QtWidgets.QVBoxLayout(monitor_panel)
        monitor_layout.setContentsMargins(0,0,0,0)
        monitor_layout.addWidget(QtWidgets.QLabel('任务监控'))
        self.task_monitor=QtWidgets.QPlainTextEdit('等待任务状态');self.task_monitor.setReadOnly(True)
        self.task_monitor.setMinimumHeight(self.task_monitor.fontMetrics().lineSpacing()*5+14)
        monitor_layout.addWidget(self.task_monitor,1);self.left_sections.addWidget(monitor_panel)
        target_panel=QtWidgets.QWidget();target_layout=QtWidgets.QVBoxLayout(target_panel)
        target_layout.setContentsMargins(0,0,0,0)
        self.target_text=QtWidgets.QLabel('尚无目标');self.target_text.setWordWrap(True);target_layout.addWidget(self.target_text)
        self.target_image=ClickableImage('目标示意图');self.target_image.setAlignment(QtCore.Qt.AlignCenter)
        self.target_image.setMinimumSize(300,100);target_layout.addWidget(self.target_image,1)
        self.target_pixmap=None;self.target_image.doubleClicked.connect(self.open_target_image)
        self.target_zoom=QtWidgets.QPushButton('放大查看目标示意图');self.target_zoom.setEnabled(False)
        self.target_zoom.clicked.connect(self.open_target_image);target_layout.addWidget(self.target_zoom)
        self.left_sections.addWidget(target_panel)
        if self.execute:target_panel.hide()
        for index in range(3):self.left_sections.setStretchFactor(index,1)
        self.left_sections.setSizes([220,180,250])
        split.addWidget(left)
        right=QtWidgets.QWidget();right_layout=QtWidgets.QVBoxLayout(right)
        header=QtWidgets.QHBoxLayout();right_layout.addLayout(header)
        header.addWidget(QtWidgets.QLabel('Agent 对话与上下文'),1)
        tools_button=QtWidgets.QPushButton('查看工具');tools_button.clicked.connect(self.show_tools);header.addWidget(tools_button)
        self.right_sections=QtWidgets.QSplitter(QtCore.Qt.Vertical);right_layout.addWidget(self.right_sections,1)
        self.right_sections.setChildrenCollapsible(False)
        self.context_tabs=QtWidgets.QTabWidget();self.right_sections.addWidget(self.context_tabs)
        current=QtWidgets.QWidget();current_layout=QtWidgets.QVBoxLayout(current)
        current_header=QtWidgets.QHBoxLayout();current_layout.addLayout(current_header)
        self.request_summary=QtWidgets.QLabel('尚无模型请求');current_header.addWidget(self.request_summary,1)
        self.request_button=QtWidgets.QPushButton('查看整轮请求');self.request_button.setEnabled(False)
        self.request_button.clicked.connect(self.open_request_detail);current_header.addWidget(self.request_button)
        self.current_tree=QtWidgets.QTreeWidget();self.current_tree.setHeaderLabels(['顺序','类型','内容'])
        self.current_tree.setColumnWidth(0,60);self.current_tree.setColumnWidth(1,150)
        self.current_tree.itemDoubleClicked.connect(self.open_detail);current_layout.addWidget(self.current_tree,1)
        current_layout.addWidget(QtWidgets.QLabel('按最近一次实际请求顺序显示；后续模型输出可能尚未进入请求。'))
        self.context_tabs.addTab(current,'当前请求')
        history=QtWidgets.QWidget();history_layout=QtWidgets.QVBoxLayout(history)
        self.context_tree=QtWidgets.QTreeWidget();self.context_tree.setHeaderLabels(['时间','类型 / 状态','内容'])
        self.context_tree.setColumnWidth(0,100);self.context_tree.setColumnWidth(1,110)
        self.context_tree.itemDoubleClicked.connect(self.open_detail)
        history_layout.addWidget(self.context_tree,1)
        history_layout.addWidget(QtWidgets.QLabel('按首次出现的时间排列；状态标明最近请求中、历史或等待下一次请求。'))
        self.context_tabs.addTab(history,'历史记录')
        events_panel=QtWidgets.QWidget();events_layout=QtWidgets.QVBoxLayout(events_panel)
        events_layout.setContentsMargins(0,0,0,0)
        events_layout.addWidget(QtWidgets.QLabel('运行事件（不是模型对话；双击查看详情）'))
        self.operation_events=QtWidgets.QTreeWidget();self.operation_events.setHeaderLabels(['时间','类型','内容'])
        self.operation_events.setColumnWidth(0,85);self.operation_events.setColumnWidth(1,170)
        self.operation_events.itemDoubleClicked.connect(self.open_detail);events_layout.addWidget(self.operation_events,1)
        self.right_sections.addWidget(events_panel);self.right_sections.setStretchFactor(0,3);self.right_sections.setStretchFactor(1,1)
        self.right_sections.setSizes([450,180])
        split.addWidget(right);split.setStretchFactor(1,2)
        self.notice=QtWidgets.QLabel('历史会话只读；Agent 不会因打开记录而恢复。');self.notice.setWordWrap(True);outer.addWidget(self.notice)
        controls=QtWidgets.QHBoxLayout();outer.addLayout(controls)
        self.buttons={}
        for name,label in [('review','立即复核'),('arrived','人工确认（备用）'),
                           ('skip','跳过当前子任务'),('pause','暂停任务'),('resume','恢复'),('continue','继续'),('cancel','取消任务')]:
            button=QtWidgets.QPushButton(label);button.clicked.connect(lambda _=False,n=name:self.send_command(n))
            controls.addWidget(button);self.buttons[name]=button
            if self.execute and name in ('arrived','skip'):button.hide()
        if self.execute:
            button=QtWidgets.QPushButton('结束当前段，进入 T3')
            button.clicked.connect(lambda: self.send_command('enter_t3'))
            controls.addWidget(button)
            self.buttons['enter_t3']=button
            button=QtWidgets.QPushButton('暂停并保存退出')
            button.clicked.connect(lambda: self.send_command('save_exit'))
            controls.addWidget(button)
            self.buttons['save_exit']=button
        self.marker=QtWidgets.QPushButton('标记现场')
        self.marker.setToolTip('仅记录输入框内容，不发送给模型。留空时标记北门打开 door_open。')
        self.marker.clicked.connect(self.mark_experiment)
        controls.addWidget(self.marker)
        self.message=QtWidgets.QLineEdit();self.message.setPlaceholderText('需要澄清时输入答复，或输入用于替换任务的新指令')
        controls.addWidget(self.message,1)
        for name,label in [('answer','发送答复'),('replace','替换任务')]:
            button=QtWidgets.QPushButton(label);button.clicked.connect(lambda _=False,n=name:self.send_command(n))
            controls.addWidget(button);self.buttons[name]=button
        if floor:
            self.floor.setCurrentIndex(self.floor.findData(floor))
        self.refresh_status()

    def select_floor(self):
        floor=self.floor.currentData()
        if not floor:return
        try:
            _,catalog=floor_files(floor)
        except (OSError,ValueError,yaml.YAMLError,TypeError,KeyError):
            self.catalog.clear();self.socket.clear()
            self.notice.setText('楼层配置无法读取，请手动选择与当前地图匹配的语义标注。');return
        self.catalog.setText(str(catalog))
        self.socket.clear()
        if catalog.is_file():
            self.notice.setText('已选择楼层标注，请选择同一楼层的导航会话。')
        else:
            self.notice.setText('当前楼层地图尚无对应语义标注，请先在该地图上标注，再选择观察会话。')

    def toggle_settings(self,expanded):
        self.settings_panel.setVisible(expanded)
        self.settings_toggle.setArrowType(QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow)
        self.settings_toggle.setText('收起会话设置' if expanded else '展开会话设置')

    def update_model_efforts(self):
        model_name = self.model.currentData()
        stages = (self.planning_thinking, self.execution_thinking, self.monitor_thinking)
        for combo, default in zip(stages, default_efforts(model_name)):
            combo.clear()
            for effort in MODEL_EFFORTS[model_name]:
                combo.addItem('无' if effort == 'off' else effort, effort)
            combo.setCurrentIndex(combo.findData(default))

    def choose_file(self,edit):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'选择文件',edit.text() or str(ROOT))
        if path:edit.setText(path)

    def choose_observation(self):
        session_root='live_execution' if self.execute else 'live_observation'
        path=QtWidgets.QFileDialog.getExistingDirectory(self,'选择导航会话目录',str(ROOT/'outputs/navigation'/session_root))
        if not path:return
        directory=Path(path)
        candidate=directory/'run/commands.sock'
        if not candidate.exists():candidate=directory/'commands.sock'
        if self.execute:self.socket.clear()
        if not candidate.is_socket():
            self.notice.setText('该目录中没有导航会话 socket，请选择正在运行的会话目录。')
            return
        elif self.execute:
            try:
                metadata=json.loads((candidate.parent.parent/'session.json').read_text())
                if (metadata['source']!='live' or metadata['execute_requested'] is not True
                        or metadata['agent_observations'] is not True):
                    raise ValueError('会话未启用实机执行或 Agent 观察')
                catalog=Path(metadata['config']['catalog'])
                if not catalog.is_file():raise ValueError('该会话的语义标注文件不可用')
            except (OSError,ValueError,KeyError,TypeError) as error:
                self.notice.setText('无法选择执行会话：'+str(error));return
            self.floor.setCurrentIndex(0)
            self.catalog.setText(str(catalog))
            self.notice.setText('已载入当前会话的语义标注。请在 RViz 确认定位并人工使能。')
        self.socket.setText(str(candidate))

    def set_reader(self,path):
        if self.reader is not None:
            self.reader.requestInterruption()
            if not self.reader.wait(2000):
                self.notice.setText('上一会话仍在读取，请稍后重试。');return False
        self.recording_dir=None
        self.session_path=Path(path);self.state=None;self.status=None;self.goals.clear();self.annotation_names={}
        self.goal_details.setPlainText('选择子任务查看完整要求')
        self.clear_elevator_transient()
        self.context_tree.clear();self.current_tree.clear();self.operation_events.clear();self.timeline=ContextTimeline();self.timeline_items=[];self.active_tools=[]
        self.latest_request_seq=None;self.request_summary.setText('尚无模型请求');self.request_button.setEnabled(False)
        self.current_task.setText('当前任务：无')
        self.target=None;self.target_text.setText('尚无目标');self.target_image.clear()
        self.target_pixmap=None;self.target_zoom.setEnabled(False)
        self.reader=SessionReader(path);self.reader.update.connect(self.update_session);self.reader.error.connect(self.reader_error)
        self.reader.start()
        return True

    def open_history(self):
        if self.process.state()!=QtCore.QProcess.NotRunning:
            self.notice.setText('当前任务仍在运行，请先结束再打开历史会话。');return
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'选择 session.sqlite',str(ROOT/'outputs/decision/agent'),'SQLite (*.sqlite)')
        if path:
            if self.set_reader(path):
                self.settings_toggle.setChecked(False)
                self.notice.setText('只读历史会话；不会自动恢复或调用模型。')

    def choose_reuse(self):
        if self.process.state()!=QtCore.QProcess.NotRunning:return
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'选择历史任务会话',str(ROOT/'outputs/decision/agent'),'SQLite (*.sqlite)')
        if not path:return
        resume=False
        if self.execute:
            mode,ok=QtWidgets.QInputDialog.getItem(self,'历史任务','执行方式',
                ['恢复任务进度','复用计划，从第一项重新执行'],0,False)
            if not ok:return
            resume=mode=='恢复任务进度'
        try:plan=self.read_worker_data('decision.agent.core.reuse', 'load_resume_task' if resume else 'load_registered_task', path)
        except (ValueError,OSError) as error:
            QtWidgets.QMessageBox.warning(self,'无法复用历史任务',str(error));return
        details=['原任务：'+plan['instruction'],'起始楼层：'+str(plan['initial_floor']),'']
        for i,requirement in enumerate(plan['goals'],1):
            details.append(str(i)+'. '+goal_requirements(dict(requirement=requirement),{}))
            details.append('完整登记：'+json.dumps(display_value(requirement),ensure_ascii=False,indent=2))
        if plan['clarifications']:
            details.append('\n登记时的澄清：')
            for item in plan['clarifications']:
                details.append('问题：'+str(item.get('question',''))+'\n答复：'+str(item.get('answer','')))
        if resume:
            progress=plan['progress']
            details.insert(0,f"将在 {progress['floor']} 从第 {len(progress['completed'])+1} 项重新决策，已核实中间检查点 {progress['checkpoint_count']} 个。")
        else:
            details.append('将从第一项重新执行。开始时会核对当前地图和标注。')
        dialog=QtWidgets.QDialog(self);dialog.setWindowTitle('预览历史任务');dialog.resize(760,650)
        layout=QtWidgets.QVBoxLayout(dialog);preview=QtWidgets.QPlainTextEdit();preview.setReadOnly(True)
        preview.setPlainText('\n'.join(details));layout.addWidget(preview)
        buttons=QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok|QtWidgets.QDialogButtonBox.Cancel)
        buttons.button(QtWidgets.QDialogButtonBox.Ok).setText('使用此任务')
        buttons.button(QtWidgets.QDialogButtonBox.Cancel).setText('取消')
        buttons.accepted.connect(dialog.accept);buttons.rejected.connect(dialog.reject);layout.addWidget(buttons)
        if dialog.exec_()!=QtWidgets.QDialog.Accepted:return
        self.reuse_path=str(Path(path).resolve());self.reuse_plan=plan
        self.reuse_label.setText(Path(path).parent.name+' / '+Path(path).name)
        self.instruction.setText(plan['instruction']);self.instruction.setReadOnly(True)
        self.planning_thinking.setEnabled(False)
        if resume:
            self.reuse_label.setText(f"恢复第 {len(progress['completed'])+1} 项 · {Path(path).parent.name}")
            self.notice.setText('请核对当前楼层，定位后停稳并使能，再启动恢复。')
        else:
            self.notice.setText('已选择历史登记，开始时从第一项执行。')

    def clear_reuse(self):
        self.reuse_path=self.reuse_plan=None
        self.reuse_label.setText('未选择历史任务');self.instruction.setReadOnly(False)
        self.planning_thinking.setEnabled(self.process.state()==QtCore.QProcess.NotRunning)

    def load_reuse(self,path):
        plan=self.read_worker_data('decision.agent.core.reuse', 'load_registered_task', path)
        self.reuse_path=str(Path(path).resolve());self.reuse_plan=plan
        self.reuse_label.setText(Path(path).parent.name+' / '+Path(path).name)
        self.instruction.setText(plan['instruction']);self.instruction.setReadOnly(True)
        self.planning_thinking.setEnabled(False)

    def show_experiments(self):
        if self.process.state()!=QtCore.QProcess.NotRunning:
            self.notice.setText('请等待当前任务结束后再进入实验窗口。')
            return
        if not self.socket.text().strip() or not Path(self.socket.text().strip()).is_socket():
            self.notice.setText('请先选择有效的自主导航会话。');return
        if self.reuse_plan is not None or self.cross_floor.isChecked():
            self.notice.setText('论文实验只运行同层新任务，请先取消跨楼层和历史复用。');return
        from .experiments.ui import ExperimentDialog
        try:
            dialog=ExperimentDialog(ROOT/'outputs/decision/experiments',self)
            if dialog.exec_()!=QtWidgets.QDialog.Accepted:return
            args=dialog.arguments()
        except (OSError,ValueError,KeyError) as exc:
            self.notice.setText(str(exc));return
        self.experiment=True
        self.recording_dir=None
        self.launch_worker(args)

    def mark_experiment(self):
        if self.experiment and self.process.state()==QtCore.QProcess.Running:
            text=self.message.text().strip() or 'door_open'
            self.process.write(('mark '+text.replace('\n',' ')+'\n').encode())

    def start_task(self):
        if self.process.state()!=QtCore.QProcess.NotRunning:return
        socket=self.socket.text().strip();catalog=self.catalog.text().strip();instruction=self.instruction.text().strip()
        if not socket or (not Path(socket).exists() and not (self.replay and self.auto_follow)) or not Path(catalog).is_file() or not instruction:
            self.notice.setText('请提供存在的导航 socket、语义标注和非空任务。');return
        socket=str(Path(socket).resolve());catalog=str(Path(catalog).resolve())
        name=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        workflow='shadow' if self.replay else 'execute' if self.execute else 'manual'
        prefix='replay_ui' if self.replay else 'live_ui' if self.execute else 'manual_ui'
        output=ROOT/'outputs/decision/agent'/f'{prefix}_{name}'
        if not self.set_reader(output/'session.sqlite'):return
        self.recording_dir=output
        args=['-B','-m','decision.agent',workflow,'--runtime-socket',socket,'--catalog',catalog,
              '--instruction',instruction,'--interactive','--gui-commands','--duration',str(self.duration.value()),
              '--output',str(output),'--model',self.model.currentData(),'--thinking-mode','planning',
              '--planning-thinking-mode',self.planning_thinking.currentData(),
              '--execution-thinking-mode',self.execution_thinking.currentData(),
              '--monitor-thinking-mode',self.monitor_thinking.currentData()]
        if self.reuse_plan is not None:
            flag='--resume-session' if 'progress' in self.reuse_plan else '--reuse-session'
            args.extend([flag,self.reuse_path,'--reuse-digest',self.reuse_plan['digest']])
        if self.cross_floor.isChecked():
            args.append('--cross-floor')
        if not self.replay:
            args.extend(['--t3-selection',self.t3_selection.currentData()])
        if not self.replay and self.record_bag.isChecked():
            args.append('--record-bag')
            if not self.bag_rgb.isChecked():args.append('--bag-without-rgb')
        if self.replay:args.append('--require-bag')
        if self.replay and self.auto_follow:args.append('--auto-follow')
        if self.replay and self.auto_follow_single_person:args.append('--auto-follow-single-person')
        self.launch_worker(args)

    def launch_worker(self,args):
        self.buffer=b'';self.pending={};self.target=None;self.last_error='';self.task_failure=None
        self.status=None
        self.target_text.setText('等待 Agent 选择目标');self.target_image.clear()
        self.process.start(self.worker_python,args)
        self.settings_toggle.setChecked(False)
        self.notice.setText(f'正在启动 Agent（{self.mode}），等待会话初始化。')
        self.refresh_status()

    def read_stdout(self):
        self.buffer+=bytes(self.process.readAllStandardOutput())
        while b'\n' in self.buffer:
            line,self.buffer=self.buffer.split(b'\n',1)
            try:value=json.loads(line.decode('utf-8'))
            except (ValueError,UnicodeDecodeError):continue
            if not isinstance(value,dict):continue
            event=value.get('event')
            if self.experiment:
                if event=='effective_config':
                    if self.set_reader(Path(value['output'])/'session.sqlite'):
                        self.recording_dir=Path(value['output']).resolve()
                    self.notice.setText('实验记录目录 '+value['output'])
                elif event=='planning_shared':
                    self.notice.setText('正在用出发前观察生成共同计划，尚未发车。')
                elif event=='start_mismatch':
                    self.notice.setText('本次起点超出配对容差，仍记录本场，汇总时单列。')
                elif 'field_marker' in value:
                    self.notice.setText('已标记现场 '+value['field_marker'])
            if event=='progress_saved_stop_unconfirmed':
                self.task_failure='导航连接已断开，进度已保存，但停车未确认。请核对现场状态，必要时按物理急停。'
                self.notice.setText(self.task_failure)
            if value.get('reason')=='destination_observation_exited_after_rebind':
                self.task_failure='目标楼层运行时在会话切换后退出，任务已终止。请检查目标楼层运行日志。'
                self.notice.setText(self.task_failure)
            if event in ('manual_status','live_status'):
                self.status=value;self.status_received=time.monotonic()
            elif event=='elevator_transient':self.show_elevator_transient(value.get('data') or {})
            elif event=='elevator_transient_clear':self.clear_elevator_transient()
            elif event in ('replay_preparing','replay_auto_follow_started','replay_follow_requires_selection','replay_t2_failed'):
                self.notice.setText(value.get('instruction','回放准备中'))
            elif event=='operator_command':
                self.pending.pop(value.get('command_id'),None)
                self.notice.setText('操作已接收' if value.get('accepted') else '操作未执行：'+str(value.get('reason')))
                self.status=None
            elif event=='manual_target':self.show_target(value)
            elif event=='manual_reference_region_conflict':self.notice.setText(value.get('instruction','参考路径穿过绕行区域，请手动停稳。'))
            elif event=='manual_observation_stage':self.notice.setText(value.get('instruction','进入观察阶段'))
            elif event in ('destination_localization_available','elevator_stage_completed'):
                index=self.floor.findData(value.get('floor_id'))
                if index>=0:self.floor.setCurrentIndex(index)
                self.socket.setText(str(value.get('runtime_socket') or ''))
                self.notice.setText('已切换到目标楼层。请按任务监控中的提示操作。' if self.execute else
                                    '已切换到目标楼层观察会话，Agent 将继续原任务。')
            elif event=='manual_rviz_unavailable':self.notice.setText('RViz Agent 标记不可用：'+str(value.get('reason')))
            elif event=='agent_bag_recording' and value.get('status')=='failed':
                self.notice.setText('自动录包失败：'+str(value.get('error') or '请检查录制日志'))
            elif event=='agent_bag_link_unavailable':
                self.notice.setText('录包未关联到当前导航会话：'+str(value.get('error') or '请检查录制状态'))
            elif 'event_rejected' in value:self.notice.setText('操作未执行：'+str(value['event_rejected']))
        self.refresh_status()

    def read_stderr(self):
        text=bytes(self.process.readAllStandardError()).decode('utf-8','replace').strip()
        if text:
            self.last_error=text.splitlines()[-1][:350]
            self.notice.setText('Agent 进程提示：'+text[-1000:])

    def process_finished(self,code,_status):
        self.experiment=False
        self.clear_elevator_transient()
        self.status=None;self.pending.clear()
        detail='；'+self.last_error if code and self.last_error else '；会话记录可继续查看。'
        self.notice.setText(self.task_failure or f'Agent 进程已结束（退出码 {code}）'+detail)
        self.refresh_status()

    def process_error(self,error):
        if error==QtCore.QProcess.FailedToStart:self.experiment=False
        self.notice.setText('Agent 进程不可用：'+self.process.errorString());self.refresh_status()

    def show_goal_requirements(self):
        selected=self.goals.selectedItems()
        if not selected or self.state is None:
            self.goal_details.setPlainText('选择子任务查看完整要求');return
        item=selected[0]
        while item.parent() is not None:item=item.parent()
        ident=item.data(0,QtCore.Qt.UserRole)
        goal=next((g for g in self.state.get('task_goals',[]) if (g.get('requirement') or {}).get('goal_id')==ident),None)
        self.goal_details.setPlainText('选择子任务查看完整要求' if goal is None else goal_requirements(goal,self.annotation_names))

    def update_goals(self):
        selected=self.goals.selectedItems();previous=None
        if selected:
            item=selected[0]
            while item.parent() is not None:item=item.parent()
            previous=item.data(0,QtCore.Qt.UserRole)
        self.goals.clear();chosen=None
        state=self.state or {};navigation=state.get('navigation') or {}
        for index,goal in enumerate(state.get('task_goals',[]),1):
            req=goal.get('requirement') or {};ident=req.get('goal_id')
            status=goal.get('status')
            if status=='pending' and navigation.get('goal_id')==ident and navigation.get('status')=='running':status='running'
            title=f"{index}. {req.get('description') or ident}"
            item=QtWidgets.QTreeWidgetItem([title,STATUS.get(status,str(status or ''))])
            item.setData(0,QtCore.Qt.UserRole,ident);item.setToolTip(0,goal_requirements(goal,self.annotation_names))
            self.goals.addTopLevelItem(item)
            target=req.get('target_id')
            if target:
                label=self.annotation_names.get(target,target)
                item.addChild(QtWidgets.QTreeWidgetItem(['目标：'+str(label),'']))
            if req.get('kind')=='circuit':
                item.addChild(QtWidgets.QTreeWidgetItem(['用户要求方向：'+{'clockwise':'顺时针','counterclockwise':'逆时针'}.get(req.get('direction'),'未指定'),'']))
            item.setExpanded(True)
            if ident==previous:chosen=item
        if chosen is None and self.goals.topLevelItemCount():chosen=self.goals.topLevelItem(0)
        if chosen is not None:self.goals.setCurrentItem(chosen)
        else:self.show_goal_requirements()

    def update_session(self,state,events):
        previous_goals=None if self.state is None else self.state.get('task_goals')
        previous_navigation=None if self.state is None else self.state.get('navigation')
        self.state=state
        if state is not None:
            self.current_task.setText('当前任务：'+str(state.get('instruction') or ''))
        if state is not None and (state.get('task_goals')!=previous_goals or state.get('navigation')!=previous_navigation):
            self.update_goals()
        for event in events:
            stamp=datetime.fromtimestamp(event['wall_s']).strftime('%H:%M:%S')
            if event['kind']=='reference_map_prepared':
                annotations=event['value'].get('annotations') or {}
                self.annotation_names={item[key]:item.get('name') or item[key]
                    for group,key in (('points','place_id'),('regions','region_id'))
                    for item in annotations.get(group,[]) if key in item}
                self.update_goals();continue
            if event['kind'] in OPERATION_EVENTS:
                item=QtWidgets.QTreeWidgetItem([stamp,OPERATION_EVENTS[event['kind']],display_value(event_summary(event))])
                item.setData(0,QtCore.Qt.UserRole,event['seq'])
                self.operation_events.addTopLevelItem(item)
                if self.process.state()==QtCore.QProcess.Running:self.operation_events.scrollToBottom()
                continue
            before=len(self.timeline.entries)
            if event['kind']=='api_request' and 'context' in event:
                self.active_tools=event['context']['tools']
                self.show_current_request(event,stamp)
                count=len(event['context']['messages'])
                images=sum(len(message['images']) for message in event['context']['messages'])
                item=QtWidgets.QTreeWidgetItem([stamp,event_summary(event),f'{count} 条消息，{images} 张图片 · 双击查看整轮'])
                item.setData(0,QtCore.Qt.UserRole,event['seq'])
                self.context_tree.addTopLevelItem(item)
                self.timeline.request(event['context'],event['seq'])
            elif event['kind']=='api_response':
                self.timeline.response(event['value'].get('message'),event['seq'])
            elif event['kind']=='conversation_exchange':
                self.timeline.exchange(event['value'].get('messages',[]),event['seq'])
            else:continue
            self.update_timeline(stamp,before)
        self.refresh_status()

    def reader_error(self,message):self.notice.setText('会话读取暂不可用：'+message)

    def show_current_request(self,event,stamp):
        context=event['context'];messages=context['messages'];self.latest_request_seq=event['seq']
        self.current_tree.clear()
        summary=f"最近请求 {stamp} · {len(messages)} 条消息 · {sum(len(m['images']) for m in messages)} 张图片"
        if event.get('value',{}).get('model'):
            request_summary=event_summary(event)
            prefix='模型请求 · '
            if request_summary.startswith(prefix):request_summary=request_summary[len(prefix):]
            summary+=' · '+request_summary
        self.request_summary.setText(summary)
        self.request_button.setEnabled(True)
        for index,message in enumerate(messages):
            label,color=message_label(message)
            item=QtWidgets.QTreeWidgetItem([str(index+1),label,display_value(message['summary'])])
            item.setData(0,QtCore.Qt.UserRole,event['seq']);item.setData(0,QtCore.Qt.UserRole+1,index)
            self.current_tree.addTopLevelItem(item)
            for column in (0,1,2):item.setForeground(column,QtGui.QBrush(QtGui.QColor(color)))
            for number,image_index in enumerate(message['images']):
                names=message.get('image_names',[])
                name=names[number] if number<len(names) else '输入图像'
                child=QtWidgets.QTreeWidgetItem(['','图片',name+' · 双击预览'])
                child.setData(0,QtCore.Qt.UserRole,event['seq']);child.setData(0,QtCore.Qt.UserRole+1,index)
                child.setData(0,QtCore.Qt.UserRole+2,image_index);item.addChild(child)
            if message['images']:item.setExpanded(True)

    def show_elevator_transient(self,value):
        kind=value.get('kind');call=value.get('call_id')
        if kind=='request' and isinstance(value.get('request'),dict) and isinstance(call,str):
            self.transient_seq-=1;seq=self.transient_seq
            self.transient_requests[seq]=dict(request=value['request']);self.transient_calls[call]=seq
            context=request_context(self.transient_requests[seq]);stamp=datetime.now().strftime('%H:%M:%S')
            self.active_tools=context['tools'];self.show_current_request(dict(kind='api_request',value=value,context=context,seq=seq),stamp)
            item=QtWidgets.QTreeWidgetItem([stamp,'跨楼层临时请求',f"{len(context['messages'])} 条消息，{sum(len(m['images']) for m in context['messages'])} 张图片 · 双击查看"])
            item.setData(0,QtCore.Qt.UserRole,seq);self.context_tree.addTopLevelItem(item);self.transient_items.append((seq,item))
            while len(self.transient_items)>32:
                old,entry=self.transient_items.pop(0);self.context_tree.takeTopLevelItem(self.context_tree.indexOfTopLevelItem(entry))
                self.transient_requests.pop(old,None)
                self.transient_calls={key:num for key,num in self.transient_calls.items() if num!=old}
        elif kind=='response' and call in self.transient_calls:
            seq=self.transient_calls[call];record=self.transient_requests.get(seq)
            if record is None:return
            record['response']=value.get('message')
            for number,item in self.transient_items:
                if number==seq:
                    summary=json.dumps(display_value(value.get('message')),ensure_ascii=False)
                    response=QtWidgets.QTreeWidgetItem(['','模型判断',summary[:300]])
                    response.setData(0,QtCore.Qt.UserRole,seq);response.setData(0,QtCore.Qt.UserRole+5,'response')
                    item.addChild(response);item.setExpanded(True);break

    def clear_elevator_transient(self):
        for dialog in self.transient_dialogs:dialog.close()
        self.transient_dialogs.clear()
        for _,item in self.transient_items:
            index=self.context_tree.indexOfTopLevelItem(item)
            if index>=0:self.context_tree.takeTopLevelItem(index)
        self.transient_items.clear();self.transient_requests.clear();self.transient_calls.clear()
        if self.latest_request_seq is not None and self.latest_request_seq<0:
            self.latest_request_seq=None;self.current_tree.clear();self.request_button.setEnabled(False)
            self.request_summary.setText('跨楼层临时请求已清除')

    def update_timeline(self,stamp,before):
        for message in self.timeline.entries[before:]:
            label,color=message_label(message)
            item=QtWidgets.QTreeWidgetItem([stamp,label,display_value(message['summary'])])
            item.setData(0,QtCore.Qt.UserRole,message['seq'])
            item.setData(0,QtCore.Qt.UserRole+1,message['index'])
            self.context_tree.addTopLevelItem(item)
            self.timeline_items.append((item,label,color))
        for (item,label,color),message in zip(self.timeline_items,self.timeline.entries):
            signature=(message['seq'],message['index'],tuple(message['images']),tuple(message.get('image_names',[])))
            if item.data(0,QtCore.Qt.UserRole+4)!=signature:
                item.takeChildren()
                item.setData(0,QtCore.Qt.UserRole+4,signature)
                for number,image_index in enumerate(message['images']):
                    name=message.get('image_names',[])
                    title=name[number] if number<len(name) else '输入图像'
                    image=QtWidgets.QTreeWidgetItem(['','图片',title+' · 双击预览'])
                    image.setData(0,QtCore.Qt.UserRole,message['seq'])
                    image.setData(0,QtCore.Qt.UserRole+1,message['index'])
                    image.setData(0,QtCore.Qt.UserRole+2,image_index)
                    item.addChild(image)
                if message['images']:item.setExpanded(True)
            brush=QtGui.QBrush(QtGui.QColor(color if message['active'] and not message['pending'] else '#9aa3b0'))
            status='等待下一次请求' if message['pending'] and message['active'] else ('最近请求中' if message['active'] else '历史')
            item.setText(1,label+' · '+status)
            item.setText(2,display_value(message['summary'])+('（模型输入采用精简表示）' if message.get('representation_changed') else ''))
            item.setData(0,QtCore.Qt.UserRole,message['seq'])
            item.setData(0,QtCore.Qt.UserRole+1,message['index'])
            for column in (0,1,2):item.setForeground(column,brush)
            for index in range(item.childCount()):
                for column in (0,1,2):item.child(index).setForeground(column,brush)
        if len(self.timeline.entries)>before and self.process.state()==QtCore.QProcess.Running:
            self.context_tree.scrollToBottom()

    def read_worker_data(self, module, name, *args):
        if self.worker_python == sys.executable:
            from importlib import import_module

            return getattr(import_module(module), name)(*args)
        script = ('from importlib import import_module\nimport json\nimport sys\n'
                  'function = getattr(import_module(sys.argv[1]), sys.argv[2])\n'
                  'print(json.dumps(function(*sys.argv[3:])))')
        try:
            result = subprocess.run([self.worker_python, '-B', '-c', script, module, name, *args],
                                    cwd=ROOT, capture_output=True, text=True, timeout=5)
        except subprocess.TimeoutExpired as error:
            raise ValueError('读取 Agent 数据超时') from error
        if result.returncode:
            raise ValueError(result.stderr.strip().splitlines()[-1] if result.stderr.strip() else '无法读取 Agent 数据')
        return json.loads(result.stdout)

    def show_tools(self):
        try:
            tools=self.read_worker_data('decision.agent.tools.framework','native_tools')
        except (OSError,ValueError) as error:
            self.notice.setText('无法读取工具说明：'+str(error));return
        dialog=QtWidgets.QDialog(self);dialog.setWindowTitle('Agent 工具与参数');dialog.resize(950,650)
        outer=QtWidgets.QVBoxLayout(dialog)
        outer.addWidget(QtWidgets.QLabel('● 已包含于最近一次模型请求；○ 其他已实现工具。模型每轮可用工具可能不同。'))
        layout=QtWidgets.QHBoxLayout();outer.addLayout(layout)
        items=QtWidgets.QListWidget();detail=QtWidgets.QPlainTextEdit()
        detail.setReadOnly(True);layout.addWidget(items,1);layout.addWidget(detail,3)
        for tool in tools:
            name=tool['function']['name']
            items.addItem(('● ' if name in self.active_tools else '○ ')+name)
        items.currentRowChanged.connect(lambda row:detail.setPlainText(
            json.dumps(tools[row]['function'],ensure_ascii=False,indent=2) if row>=0 else ''))
        if tools:items.setCurrentRow(0)
        dialog.exec_()

    def open_detail(self,item,_column):
        if self.session_path is None or self.detail_reader is not None:return
        seq=item.data(0,QtCore.Qt.UserRole)
        if isinstance(seq,int) and seq<0:
            self.show_transient_detail(seq,item.data(0,QtCore.Qt.UserRole+1),item.data(0,QtCore.Qt.UserRole+2),
                                       response=item.data(0,QtCore.Qt.UserRole+5)=='response')
            return
        self.detail_selection=(item.data(0,QtCore.Qt.UserRole+1),item.data(0,QtCore.Qt.UserRole+2))
        self.detail_reader=DetailReader(self.session_path,seq)
        self.detail_reader.ready.connect(self.show_detail)
        self.detail_reader.error.connect(lambda message:self.notice.setText('详情读取失败：'+message))
        self.detail_reader.finished.connect(self.detail_finished);self.detail_reader.start()

    def open_request_detail(self):
        if self.session_path is None or self.detail_reader is not None or self.latest_request_seq is None:return
        if self.latest_request_seq<0:
            self.show_transient_detail(self.latest_request_seq,None,None);return
        self.detail_selection=(None,None)
        self.detail_reader=DetailReader(self.session_path,self.latest_request_seq)
        self.detail_reader.ready.connect(self.show_detail)
        self.detail_reader.error.connect(lambda message:self.notice.setText('详情读取失败：'+message))
        self.detail_reader.finished.connect(self.detail_finished);self.detail_reader.start()

    def show_transient_detail(self,seq,index,image_index,*,response=False):
        record=self.transient_requests.get(seq)
        if record is None:return
        kind='api_response' if response else 'api_request'
        value={'message':record.get('response')} if response else {'request':record['request']}
        kind,value,images=format_event_detail(kind,value)
        value,images,selected=select_detail(kind,value,images,index,image_index)
        dialog=DetailDialog(kind,value,images,self,image_index=selected,message_only=index is not None)
        self.transient_dialogs.append(dialog)
        try:dialog.exec_()
        finally:
            if dialog in self.transient_dialogs:self.transient_dialogs.remove(dialog)

    def show_detail(self,kind,value,images):
        index,image_index=self.detail_selection or (None,None)
        value,images,selected=select_detail(kind,value,images,index,image_index)
        dialog=DetailDialog(kind,value,images,self,image_index=selected,message_only=index is not None);dialog.exec_()

    def detail_finished(self):
        self.detail_reader=None

    def show_target(self,value):
        self.target=value
        self.target_pixmap=None;self.target_image.clear();self.target_zoom.setEnabled(False)
        heading=('必须满足，容差 '+str(value.get('yaw_tolerance_degrees'))+'°' if value.get('yaw_required')
                 else '仅供参考' if len(value.get('target_map_xy_yaw') or ())==3 else '未指定')
        route=value.get('route_waypoints')
        route_text=(f'共 {len(route)} 个点，顺序见 RViz 和示意图' if route else '单目标')
        missing=value.get('rviz_missing_height_indices') or []
        approx=value.get('rviz_approximate_height_indices') or []
        height_note=('\nRViz 未显示的点：'+str([i+1 for i in missing]) if missing else '')
        if approx:height_note+='\nRViz 高度近似的点：'+str([i+1 for i in approx])
        self.target_text.setText('目标：'+str(value.get('goal_id'))+'\n地图位姿：'+str(value.get('target_map_xy_yaw'))+
            '\n位置容差：'+str(value.get('position_tolerance_m'))+' m；朝向：'+heading+
            '\n建议路线：'+route_text+
            height_note+'\n路线仅供人工参考；请结合 RViz 和现场判断。')
        path=value.get('target_image')
        if path and self.session_path is not None:
            try:
                candidate=Path(path).resolve();candidate.relative_to(self.session_path.parent.resolve())
                if candidate.suffix.lower()=='.png':
                    pix=QtGui.QPixmap(str(candidate))
                    if not pix.isNull():
                        self.target_pixmap=pix;self.target_zoom.setEnabled(True)
                        self.target_image.setPixmap(pix.scaled(450,350,QtCore.Qt.KeepAspectRatio,QtCore.Qt.SmoothTransformation))
            except (OSError,ValueError):pass

    def open_target_image(self):
        if self.target_pixmap is not None and not self.target_pixmap.isNull():
            ImageDialog(self.target_pixmap,'目标示意图',self).exec_()

    def set_status_text(self,text):
        update_readonly_text(self.status_label,text)

    def refresh_status(self):
        self.refresh_recording()
        running=self.process.state()==QtCore.QProcess.Running
        fresh=running and self.status is not None and time.monotonic()-self.status_received<3.
        if fresh and self.pending and any(time.monotonic()-value['sent']>5. for value in self.pending.values()):
            self.pending.clear();self.notice.setText('操作确认超时，结果未确定；请核对当前状态。程序不会自动重试。')
        if fresh:
            s=self.status;pose=s.get('origin_pose')
            loc='有效' if s.get('localization_status')=='valid' and not s.get('input_stale') and pose is not None else '不可用或过期'
            route=''
            if s.get('route_index') is not None:
                route=f" ｜ 下一途经点 {s['route_index']+1}/{s.get('route_count')}（定位估计）"
            route_progress=''
            if self.execute and s.get('route_count'):
                count=s['route_count'];visited=s.get('route_visited_count')
                if visited is None:
                    route_progress='\n途经点进度：暂不可用'
                else:
                    route_progress=f'\n已通过 {visited}/{count} 个路线点'
                    if visited<count:
                        route_progress+=f' ｜ 当前目标：第 {visited+1} 点'
            task=STATUS.get(s.get('status'),s.get('status'));nav=STATUS.get(s.get('navigation_status'),s.get('navigation_status'))
            if s.get('status')=='waiting_seating' and self.t3_selection.currentData()!='auto':
                task='T3 等待 RViz 人工选点或检查选定目标'
                if s.get('reason')=='operator_t3_waiting_for_frame':
                    task='T3 等待停稳后的新画面'
            if self.execute and s.get('status')=='waiting_navigation':
                task='自主导航中，等待到达检查'
            stopped='是' if s.get('stopped') is True else '否' if s.get('stopped') is False else '未知'
            if s.get('reason')=='model_text_without_task_registration':
                task='模型只返回文字，任务尚未登记；请查看输出并答复或替换任务'
            elif s.get('reason')=='model_action_missing':
                task='模型未提交执行动作（'+str(task)+'）'
            elif s.get('reason')=='model_temporarily_unavailable':
                task='模型服务暂时不可用，等待自动重试'
            elif s.get('status')=='waiting_user' and s.get('reason'):
                task='等待用户继续（'+s['reason']+'）'
            elif s.get('reason')=='awaiting_destination_manual_arm':
                task='请在一楼新 RViz 确认停稳并人工使能'
            preview=s.get('reference_preview') or {}
            index=s.get('route_index') if s.get('route_index') is not None else 0
            expected=str(s.get('call_id'))+':'+str(index)
            preview=preview if preview.get('owner')==s.get('call_id') and preview.get('request_id')==expected else {}
            preview_error=s.get('reference_preview_error')
            ref=('观测失效' if s.get('input_stale') or s.get('localization_status')!='valid' else
                 '不可用：'+str(preview_error) if preview_error else
                 '已生成' if preview.get('status')=='reference_ready' else
                 '未生成：'+str(preview.get('reason') or preview.get('status') or '等待目标'))
            if self.replay:ref='请查看 RViz 和运行记录'
            if s.get('environment_fault'):ref='局部环境图体素超限，正在等待重建'
            if s.get('association_waiting'):ref='等待同一地图重新关联，并取得新停稳证据'
            if self.execute:
                ref=str(s.get('planning_reason') or s.get('planning_status') or '等待目标')
                route+=f" ｜ 底盘：{s.get('chassis_state') or '未知'}"
                if s.get('recovery_auto') is not None:
                    task=('等待撤销目标并停稳' if s.get('status')=='stopping' else
                          '等待有效定位和停稳，请先不要使能' if s.get('waiting_rearm_ready') else
                          '正在重新使能，请等待' if s['recovery_auto'] and s.get('chassis_state') in ('checking_stationary','arming') else
                          '已暂停，停稳后重新使能即可续跑' if s['recovery_auto'] else
                          '已暂停，核对定位、停稳并使能后点击恢复')
            mode=self.mode
            self.set_status_text(f"{mode} ｜ 定位：{loc} ｜ 位姿：{pose} ｜ Agent：{task} ｜ "
                f"静止估计：{stopped} ｜ 导航：{nav} ｜ 模型：{'请求中' if s.get('model_busy') else '空闲'}{route}"
                f" ｜ 参考路径：{ref} ｜ 定位源时间：{s.get('source_stamp_s')}")
            distance=s.get('goal_distance_m');dwell=s.get('arrival_dwell_s');monitor=s.get('monitor') or {}
            detail=('目标距离 %.2f m（容差 %.2f m）'%(distance,s.get('goal_tolerance_m'))
                    if isinstance(distance,(int,float)) and isinstance(s.get('goal_tolerance_m'),(int,float)) else '目标距离不可用')
            if isinstance(dwell,(int,float)):
                detail+=' ｜ 连续停稳 %.1f/%.1f s'%(dwell,s.get('arrival_dwell_required_s',0.))
            yaw=s.get('goal_yaw_error_rad');yaw_limit=s.get('goal_yaw_tolerance_rad')
            if isinstance(yaw,(int,float)) and isinstance(yaw_limit,(int,float)):
                detail+=' ｜ 朝向偏差 %.0f°（容差 %.0f°）'%(math.degrees(yaw),math.degrees(yaw_limit))
            trigger=(monitor.get('last_trigger') or {}).get('reasons') or []
            review=monitor.get('last_review') or {}
            summary=('子任务：'+str(s.get('goal_description') or '等待登记')+'（'+str(s.get('floor_id') or '楼层未知')+'）'+
                route_progress+
                '\n'+detail+' ｜ 停稳：'+stopped+
                '\n参考路径：'+ref+(' ｜ '+route.strip(' ｜') if route else '')+
                '\n监控重点：'+str(monitor.get('focus') or '等待子任务')+
                '\n最近触发：'+('、'.join(MONITOR_TRIGGER_LABELS.get(x.get('kind'),str(x.get('kind','未知'))) for x in trigger) if trigger else '无')+
                '\n模型判断：'+MONITOR_REVIEW_LABELS.get(review.get('result'),str(review.get('result') or '无'))+
                ('\n判断依据：'+str(review['evidence']) if review.get('evidence') else ''))
            if s.get('reason')=='awaiting_destination_manual_arm':
                summary='等待一楼重新使能。请确认定位与停稳，再在新 RViz 点击“轮椅使能”。\n'+summary
            if s.get('follow_motion_paused'):
                hint='跟随运动已暂停，仍在复核结束条件。可在 RViz 继续跟随。' if s.get('stopped') is True else '已暂停跟随指令，等待确认停稳。'
                summary=hint+'\n'+summary
            passage_hint = s.get('operator_instruction')
            if passage_hint:
                summary=passage_hint+'\n'+summary
            conditional=monitor.get('conditional_review') or {}
            if s.get('navigation_status')=='blocked' and s.get('blockage'):
                summary+='\n当前规划反馈：'+blockage_text(s['blockage'])
            elif s.get('detour_preview_conflict'):
                summary+='\n当前参考路径仍经过上一次的阻点，请停稳核对。'
            seating_hint={
                'seating_observation_reference_waiting':'当前位置暂不可规划，保留观测目标，等待重新生成路线。',
                'seating_observation_start_occupied':'车身范围持续被判为占据，请停稳核对当前位置。观测目标仍保留。',
                'seating_observation_reselect_after_stop':'原观测路线持续受阻，停稳后将用新扫描和画面重新选点。',
            }.get(s.get('reason'))
            if seating_hint:
                summary+='\n补充观测：'+seating_hint
            if conditional:
                region_name=self.annotation_names.get(conditional.get('region_id'),conditional.get('region_id'))
                region_label={'inside':'区域内','outside':'区域外','unknown':'定位不可用'}.get(conditional.get('region_state'),'未知')
                phase={'inactive':'未启用','pending':'等待复核','reviewing':'正在复核',
                       'waiting_observation':'等待新观察'}.get(conditional.get('phase'),'未知')
                if conditional.get('phase')=='reviewing' and s.get('model_busy'):phase='模型判断中'
                summary+='\n复核区域：'+str(region_name)+' ｜ '+region_label+' ｜ '+phase
                completion_region=s.get('completion_region_id')
                summary+='\n完成时区域检查：'+(str(self.annotation_names.get(completion_region,completion_region)) if completion_region else '未登记')
            if s.get('stage_type')=='follow' and not self.replay:
                follow=s.get('follow_status') or {}
                summary+='\n跟随状态：'+str(follow.get('status') or '尚未启动')
                if follow.get('reason'):summary+='；原因：'+str(follow['reason'])
            if self.replay:
                follow=s.get('follow_status') or {}
                summary+='\nT2 跟随：'+str(follow.get('status') or '尚未启动')
                if follow.get('reason'):summary+='；原因：'+str(follow['reason'])
                t2=s.get('t2_result') or {}
                if t2:
                    summary+='\n最近 T2：'+str(t2.get('event'))+' ｜ 选择：'+str(t2.get('selection') or '无')
                    if t2.get('reason'):summary+=' ｜ '+str(t2['reason'])
                    if t2.get('timing'):summary+='\n耗时：'+str(t2['timing'])
                summary+='\n回放中的移动不代表跟随建议已执行。'
            if s.get('elevator_status'):
                states={'monitoring_ride':'周期判断乘梯是否完成',
                        'awaiting_destination_localization':'已判断离开电梯，正在切换并定位目标楼层',
                        'completed':'目标楼层定位已建立'}
                if s.get('elevator_standard_start'):
                    states.update(monitoring_ride='周期判断是否到达标准起点',
                                  awaiting_destination_localization='已判断到达标准起点，正在定位目标楼层')
                handoff=s.get('floor_handoff') or {}
                if s.get('elevator_manual_selection'):
                    manual_hint={
                        'stopping_source':'正在切换到目标楼层的人工选点窗口',
                        'waiting_manual_pose':'在目标楼层 RViz 用 Ground Pose Estimate 选点，核对雷达叠图后点击 Confirm Initial Pose。窗口已关闭时可点“重开选点窗口”。',
                        'starting_destination':'已确认人工起点，正在等待目标楼层地图配准',
                    }
                    states['awaiting_destination_localization']=manual_hint.get(handoff.get('status'),
                        '人工选点窗口未启动，排查下方原因后点“重开选点窗口”')
                decision=s.get('elevator_decision') or {}
                hint=s.get('error') or s.get('reason')
                wait_reason=handoff.get('wait_reason')
                if handoff.get('localization_ready'):
                    states['awaiting_destination_localization']='已取得目标楼层定位，正在切换会话'
                if wait_reason=='destination_disarm_required':
                    wait_reason='请在目标楼层 RViz 点击“取消”退出使能并停稳，保持当前定位窗口打开。'
                elif wait_reason=='destination_chassis_status_unavailable':
                    wait_reason='正在等待新鲜的底盘状态。请保持退出使能，并保留当前定位窗口。'
                elif wait_reason=='destination_registration_timeout_waiting_disarm':
                    wait_reason='目标楼层当前配准未恢复。请在目标 RViz 点击“取消”退出使能并停稳，再重新选点。'
                elif handoff.get('status')=='waiting_arm_release':
                    wait_reason='目标楼层会话已切换，正在等待目标 RViz 开放人工使能。'
                if hint=='destination_registration_timeout':
                    hint='上一次配准超时，未取得有效的目标楼层定位。'
                elif isinstance(hint,str) and hint.startswith('destination_rebind_failed'):
                    detail=hint.partition(': ')[2]
                    hint='上一次已取得配准，但会话换绑检查未通过。'+(' '+detail if detail else '')
                elif hint=='waiting_source_execution_exit':
                    states['monitoring_ride']='已退出使能，正在关闭二楼导航。请等待交接完成。'
                    hint=None
                elif hint=='destination_observation_exited':
                    hint='目标楼层观察进程已退出。'
                elif hint=='model_temporarily_unavailable':
                    hint='模型服务暂时不可用。将按监控周期使用新观测重试。'
                elif self.execute and s['elevator_status']=='monitoring_ride' and not hint:
                    hint='二楼导航已退出。请使用原车手柄乘梯，并驶到一楼标准起点。'
                summary=('乘梯任务：'+str(s.get('goal_description') or '')+
                    '\n阶段：'+states.get(s['elevator_status'],str(s['elevator_status']))+
                    '\n地图切换：'+str(handoff.get('status') or '尚未开始')+
                    ('（'+str(wait_reason)+'）' if wait_reason else '')+
                    ('\n最近提示：'+str(hint) if hint else '')+
                    ('\n最近判断：'+str(decision.get('judgment'))+'；'+str(decision.get('evidence')) if decision else '')+
                    '\n乘梯图像与逐次判断仅在监测期间保留。')
            update_readonly_text(self.task_monitor,summary)
        else:
            self.set_status_text(self.mode+' ｜ '+('等待新状态或连接已失效' if running else '未连接；历史记录为只读'))
            update_readonly_text(self.task_monitor,'等待任务状态')
        busy=bool(self.pending);status=self.status.get('status') if fresh else None
        nav=self.status.get('navigation_status') if fresh else None
        passage=fresh and (status=='waiting_passage' or self.status.get('reason')=='assisted_passage_paused')
        self.marker.setVisible(self.experiment)
        self.marker.setEnabled(fresh)
        for name,button in self.buttons.items():
            enabled=fresh and not busy
            if name=='arrived':enabled=enabled and (self.status.get('manual_confirmation_available') or
                nav=='running' and self.status.get('call_id') is not None)
            elif name=='review':
                manual_picker=fresh and self.status.get('elevator_manual_selection') is True
                button.setText('重开选点窗口' if manual_picker else '立即复核')
                if fresh and self.status.get('elevator_standard_start') and self.status.get('elevator_status')=='awaiting_destination_localization':
                    handoff_status=(self.status.get('floor_handoff') or {}).get('status')
                    enabled=enabled and manual_picker and status=='waiting_monitor' and handoff_status in (None,'waiting_manual_pose')
                else:
                    enabled=enabled and self.status.get('goal_id') is not None and status in ('ready','waiting_navigation','waiting_observation','waiting_monitor')
            elif name=='skip':enabled=enabled and self.status.get('goal_id') is not None and status not in ('waiting_user','stopping','succeeded','partial','failed','cancelled') and not (self.status.get('elevator_status') or self.status.get('assisted_passage_for'))
            elif name=='resume':
                button.setText('已使能，进入 T3' if fresh and self.status.get('entering_t3') else '恢复')
                enabled=enabled and status=='paused'
            elif name=='save_exit':
                enabled=enabled and status not in ('waiting_user','succeeded','partial','failed','cancelled') and (
                    status!='stopping' or self.status.get('recovery_auto') is not None)
            elif name=='continue':enabled=enabled and status=='waiting_user'
            elif name=='answer':enabled=enabled and status=='needs_clarification'
            elif name=='pause':enabled=enabled and status not in ('paused','stopping','succeeded','partial','failed','cancelled')
            elif name in ('cancel','replace'):enabled=enabled and status not in ('stopping','succeeded','partial','failed','cancelled')
            if name=='replace' and (self.status or {}).get('elevator_status'):enabled=False
            if self.execute and (self.status or {}).get('recovery_auto') is not None:
                if name=='cancel':enabled=fresh and not busy
                elif name not in ('resume','save_exit'):enabled=False
            if passage and name in ('arrived','review','skip','replace'):
                enabled=False
            if (self.replay or self.execute) and name in ('arrived','skip'):enabled=False
            if name=='enter_t3':
                button.setVisible(bool(fresh and self.status.get('can_enter_t3')))
                enabled=fresh and not busy and self.status.get('can_enter_t3')
            if self.experiment and name not in ('pause','resume','continue','answer','cancel'):enabled=False
            button.setEnabled(bool(enabled))
        self.start_button.setEnabled(self.process.state()==QtCore.QProcess.NotRunning)
        self.history_button.setEnabled(self.process.state()==QtCore.QProcess.NotRunning)
        editable=self.process.state()==QtCore.QProcess.NotRunning
        self.t3_selection.setEnabled(editable)
        self.bag_rgb.setEnabled(editable and self.record_bag.isChecked())
        for field in (self.socket,self.catalog,self.instruction,self.duration,self.floor,self.cross_floor,self.record_bag,self.reuse_button,self.reuse_clear,*self.browse_buttons):field.setEnabled(editable)
        for field in (self.model, self.execution_thinking, self.monitor_thinking):
            field.setEnabled(editable)
        self.planning_thinking.setEnabled(editable and self.reuse_plan is None)

    def remove_recording(self):
        if self.replay or self.process.state()!=QtCore.QProcess.NotRunning:return
        folder=self.recording_dir
        try:
            current=saved_recording(folder)
            if not current or not current[1]:return
            bag,size,*_=current[1]
            title=folder.name
            if folder.parent.name=='runs':
                title=json.loads((folder/'run.json').read_text())['slot_id']
            prompt=f'{title}　{size/1024**2:.1f} MiB\n{bag}\n\n永久删除这个 bag？对话、日志和采集报告会保留。'
            box=QtWidgets.QMessageBox
            if box.question(self,'删除上次录包',prompt,box.Yes|box.No,box.No)!=box.Yes:return
            if (self.process.state()!=QtCore.QProcess.NotRunning or self.recording_dir!=folder
                    or saved_recording(folder)!=current):
                raise ValueError('会话或录包已变化，请重新核对')
            bag.unlink()
            self.notice.setText('已删除录包，保留其他记录。')
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as error:
            QtWidgets.QMessageBox.warning(self,'未删除录包',str(error))
        finally:
            self.refresh_recording()

    def refresh_recording(self):
        if self.replay:return
        self.delete_bag.setEnabled(False)
        folder=self.recording_dir
        if folder is None and self.session_path and self.process.state()==QtCore.QProcess.NotRunning:
            folder=self.session_path.parent
        try:
            recording=saved_recording(folder)
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as error:
            recording=({'status':'failed','error':str(error)},None)
        if recording:
            value,target=recording
            self.delete_bag.setEnabled(bool(target and self.recording_dir and self.process.state()==QtCore.QProcess.NotRunning))
            labels={'preparing':'检查传感器','starting':'正在启动','recording':'录制中',
                    'validating':'正在校验','missing':'文件已移除',
                    'finalizing':'正在关闭与校验','saved':'已保存','needs_review':'已保存，需检查','failed':'失败'}
            label=labels.get(value.get('status'),'准备中')
            detail=value.get('bag') or value.get('error') or ''
            text='自动录包：'+label+(' ｜ '+str(detail) if detail else '')
        elif self.record_bag.isChecked() and self.process.state()!=QtCore.QProcess.NotRunning:
            text='自动录包：等待任务登记完成'
        else:text='自动录包：未启用'
        self.recording_label.setText(text);self.recording_label.setToolTip(text)

    def send_command(self,name):
        if self.status is None or self.pending or time.monotonic()-self.status_received>=3.:return
        if name in ('skip','enter_t3'):
            identity=tuple(self.status.get(k) for k in ('task_id','revision','goal_id','call_id'))
            goal=self.status.get('goal_description') or '当前子任务'
            prompt=('结束“'+str(goal)+'”并记为跳过？将撤销当前目标和提前选点。\n'
                    '停稳后请检查定位和使能状态，必要时重新使能，再点击“已使能，进入 T3”。\n'
                    '随后在 RViz 重新选点，通过检查后轮椅会自动行驶。' if name=='enter_t3' else
                    '跳过“'+str(goal)+'”？该子任务会记录为未完成，活动参考目标将被取消。\n此操作不会让轮椅或手柄停车。')
            result=QtWidgets.QMessageBox.question(self,'结束当前段，进入 T3' if name=='enter_t3' else '跳过当前子任务',prompt,
                QtWidgets.QMessageBox.Yes|QtWidgets.QMessageBox.No,QtWidgets.QMessageBox.No)
            if result!=QtWidgets.QMessageBox.Yes:return
            if (self.status is None or self.pending or time.monotonic()-self.status_received>=3. or
                    identity!=tuple(self.status.get(k) for k in ('task_id','revision','goal_id','call_id'))):
                self.notice.setText('任务状态已变化，请重新检查当前子任务。');return
        text=self.message.text().strip() if name in ('answer','replace') else None
        if name in ('answer','replace') and not text:self.notice.setText('请先输入答复或新任务。');return
        identity=uuid.uuid4().hex;s=self.status
        call_id=s.get('confirmation_call_id') if name=='arrived' and s.get('confirmation_call_id') else s['call_id']
        value=dict(command_id=identity,name=name,task_id=s['task_id'],revision=s['revision'],
                   goal_id=s['goal_id'],call_id=call_id,text=text)
        if self.process.write((json.dumps(value,ensure_ascii=False)+'\n').encode('utf-8'))<0:
            self.notice.setText('命令发送失败，未自动重试。');return
        self.pending[identity]=dict(name=name,sent=time.monotonic());self.notice.setText('等待 Agent 确认操作……');self.refresh_status()

    def closeEvent(self,event):
        if self.process.state()!=QtCore.QProcess.NotRunning:
            if self.execute:
                self.notice.setText('请先点击“暂停并保存退出”或“取消任务”，等待进程结束后关闭窗口。')
                event.ignore();return
            if self.status is not None and not self.pending:self.send_command('cancel')
            if not self.process.waitForFinished(2000):
                self.process.terminate()
                if not self.process.waitForFinished(1000):self.process.kill();self.process.waitForFinished(1000)
        if self.reader is not None:
            self.reader.requestInterruption()
            if not self.reader.wait(2000):
                self.notice.setText('会话读取尚未结束，请稍后关闭。');event.ignore();return
        if self.detail_reader is not None and not self.detail_reader.wait(2000):
            self.notice.setText('事件详情仍在读取，请稍后关闭。');event.ignore();return
        event.accept()


def main():
    parser=argparse.ArgumentParser(description='Agent 本机交互与可视化')
    parser.add_argument('--runtime-socket',default='')
    parser.add_argument('--catalog',default='')
    parser.add_argument('--worker-python',default=sys.executable,help='运行 Agent 任务的 Python，默认与窗口相同')
    parser.add_argument('--duration',type=int,default=1200)
    parser.add_argument('--floor',choices=('floor1','floor2'),default='',help='选择本机一楼或二楼语义标注预设')
    parser.add_argument('--session',default='',help='只读打开已有 session.sqlite')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--replay',action='store_true',help='连接不执行运动的 bag 回放影子会话')
    mode.add_argument('--execute',action='store_true',help='连接已启用 Agent 自主执行的导航会话')
    parser.add_argument('--reuse-session',default='',help='预载已登记的历史任务')
    parser.add_argument('--auto-follow',action='store_true',help='定位就绪后自动启动历史任务的第一项跟随')
    parser.add_argument('--auto-follow-single-person',action='store_true',help='回放画面只有一人且具备三维轨迹时直接跟随，多人时由 Agent 选人')
    parser.add_argument('--model', choices=MODEL_EFFORTS, default=DEFAULT_MODEL, help='预选长程任务模型')
    parser.add_argument('--planning-thinking-mode', help='预选登记思考强度，省略时使用模型默认值')
    parser.add_argument('--execution-thinking-mode', help='预选执行思考强度，省略时使用模型默认值')
    parser.add_argument('--monitor-thinking-mode', help='预选监控思考强度，省略时使用模型默认值')
    args=parser.parse_args()
    efforts = (args.planning_thinking_mode, args.execution_thinking_mode, args.monitor_thinking_mode)
    try:
        for effort in efforts:
            if effort is not None:
                validate_effort(args.model, effort)
    except ValueError as error:
        parser.error(str(error))
    if not 1<=args.duration<=86400:parser.error('duration 必须在 1 至 86400 秒之间')
    if args.session and not Path(args.session).is_file():parser.error('session 文件不存在')
    if args.auto_follow and (not args.replay or not args.reuse_session or not args.runtime_socket or not args.catalog):
        parser.error('--auto-follow 要求 --replay、--reuse-session、--runtime-socket 和 --catalog')
    if args.auto_follow_single_person and not args.auto_follow:
        parser.error('--auto-follow-single-person 要求 --auto-follow')
    app=QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    if args.floor and (args.runtime_socket or args.catalog):parser.error('--floor 不能与 --runtime-socket 或 --catalog 同时使用')
    window=ManualWindow(args.runtime_socket,args.catalog,args.duration,args.floor,replay=args.replay,
                        auto_follow=args.auto_follow,auto_follow_single_person=args.auto_follow_single_person,
                        execute=args.execute,worker_python=args.worker_python)
    window.model.setCurrentIndex(window.model.findData(args.model))
    for combo, effort in zip((window.planning_thinking, window.execution_thinking, window.monitor_thinking), efforts):
        if effort is not None:
            combo.setCurrentIndex(combo.findData(effort))
    if args.reuse_session:
        try:window.load_reuse(args.reuse_session)
        except (ValueError,OSError) as error:parser.error(str(error))
    if args.session:
        window.set_reader(args.session)
        window.settings_toggle.setChecked(False)
        window.notice.setText('只读历史会话；图片是当时发送的观察，不代表当前实时画面。')
    window.show()
    if args.auto_follow:QtCore.QTimer.singleShot(0,window.start_task)
    return app.exec_()


if __name__=='__main__':
    raise SystemExit(main())
