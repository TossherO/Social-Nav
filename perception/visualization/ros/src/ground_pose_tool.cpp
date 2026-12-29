#include "ground_pick.h"
#include <memory>
#include <mutex>
#include <string>
#include <QKeyEvent>
#include <QTimer>
#include <QApplication>
#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QDateTime>
#include <QGridLayout>
#include <QLabel>
#include <QLineEdit>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QScrollArea>
#include <QShortcut>
#include <QSignalBlocker>
#include <QStringList>
#include <QTextEdit>
#include <QAbstractSpinBox>
#include <QUuid>
#include <QVBoxLayout>
#include <OgreCamera.h>
#include <OgreRay.h>
#include <OgreSceneNode.h>
#include <OgreViewport.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/PoseWithCovarianceStamped.h>
#include <pluginlib/class_list_macros.h>
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/point_cloud2_iterator.h>
#include <std_msgs/Empty.h>
#include <std_msgs/String.h>
#include <rviz/display_context.h>
#include <rviz/display_group.h>
#include <rviz/ogre_helpers/arrow.h>
#include <rviz/properties/float_property.h>
#include <rviz/properties/string_property.h>
#include <rviz/tool.h>
#include <rviz/panel.h>
#include <rviz/tool_manager.h>
#include <rviz/viewport_mouse_event.h>
#include <rviz/visualization_manager.h>

namespace social_nav_rviz {
class GroundPoseTool : public rviz::Tool {
 public:
  explicit GroundPoseTool(bool initial, int search=0) : initial_(initial),search_(search) {
    shortcut_key_=search ? 0 : initial ? 'p' : 'g';
    topic_=new rviz::StringProperty("Topic",search==2 ? "/social_nav_interactive/t3_observe" :
        search==3 ? "/social_nav_interactive/t3_park" : search ? "/social_nav_interactive/follow_search_pose" :
        initial ? "/social_nav_interactive/initial_pose_candidate" : "/move_base_simple/goal",
        "Pose intent output; this tool never commands the chassis.",getPropertyContainer());
    ground_topic_=new rviz::StringProperty("Ground topic","/social_nav_interactive/ground_map",
        "Supported static terrain cells in the RViz fixed frame.",getPropertyContainer());
    resolution_=new rviz::FloatProperty("Cell size",.1,"Terrain grid resolution in metres.",getPropertyContainer());
    resolution_->setMin(.001);
  }
  ~GroundPoseTool() override { subscriber_.shutdown(); }
  void onInitialize() override {
    setName(search_==2 ? "T3 Observation Pose" : search_==3 ? "T3 Parking Pose" : search_ ? "T2 Search Pose" : initial_ ? "Ground Pose Estimate" : "Ground Nav Goal");
    arrow_.reset(new rviz::Arrow(scene_manager_,nullptr,.6,.06,.2,.12));
    arrow_->setColor(initial_ ? .2 : 1.,initial_ ? 1. : .3,initial_ ? .2 : 1.,1.);
    arrow_->getSceneNode()->setVisible(false);
    subscribe();
  }
  void activate() override {
    deactivate();subscribe();advertise();
    setStatus("Press on supported ground, drag for heading, release to submit. Esc cancels.");
  }
  void deactivate() override {
    dragging_=false;
    if (arrow_) arrow_->getSceneNode()->setVisible(false);
  }
  int processKeyEvent(QKeyEvent* event,rviz::RenderPanel*) override {
    if (event->key()!=Qt::Key_Escape) return 0;
    deactivate();return Render|Finished;
  }
  int processMouseEvent(rviz::ViewportMouseEvent& event) override {
    const auto ray=event.viewport->getCamera()->getCameraToViewportRay(
        double(event.x)/event.viewport->getActualWidth(),double(event.y)/event.viewport->getActualHeight());
    const auto o=ray.getOrigin(),d=ray.getDirection();
    const Point origin{o.x,o.y,o.z},direction{d.x,d.y,d.z};
    const std::string frame=context_->getFixedFrame().toStdString();
    if (event.leftDown()) {
      std::shared_ptr<const Terrain> terrain;
      { std::lock_guard<std::mutex> lock(mutex_);terrain=terrain_; }
      if (!terrain || terrain->frame!=frame ||
          !ground_hit(terrain->cells,resolution_->getFloat(),origin,direction,start_)) {
        deactivate();setStatus("No supported ground here (or map frame mismatch). Nothing submitted.");return Render;
      }
      frame_=frame;dragging_=true;
      arrow_->setPosition(Ogre::Vector3(start_.x,start_.y,start_.z+.05));
      setStatus(QString("Ground (%1, %2, %3). Drag at least 5 cm for heading.")
          .arg(start_.x,0,'f',3).arg(start_.y,0,'f',3).arg(start_.z,0,'f',3));
      return Render;
    }
    if (!dragging_) return 0;
    if (frame!=frame_) { deactivate();setStatus("Fixed frame changed; select again.");return Render; }
    if ((event.type==QEvent::MouseMove && event.left()) || event.leftUp()) {
      Point end;
      // Heading uses the horizontal plane through the picked ground, not Z=0
      // or another object's depth. It does not change the selected position.
      const bool valid=plane_hit(origin,direction,start_.z,end) && std::hypot(end.x-start_.x,end.y-start_.y)>=.05;
      arrow_->getSceneNode()->setVisible(valid);
      if (valid) {
        const double yaw=std::atan2(end.y-start_.y,end.x-start_.x);
        arrow_->setOrientation(Ogre::Quaternion(Ogre::Radian(yaw),Ogre::Vector3::UNIT_Z)*
            Ogre::Quaternion(Ogre::Radian(-Ogre::Math::HALF_PI),Ogre::Vector3::UNIT_Y));
        if (event.leftUp()) {
          if (publisher_.getNumSubscribers()==0) {
            deactivate();setStatus("No pose subscriber connected; nothing published. Check the session and try again.");return Render;
          }
          geometry_msgs::PoseStamped pose;pose.header.frame_id=frame_;pose.header.stamp=ros::Time::now();
          pose.pose.position.x=start_.x;pose.pose.position.y=start_.y;pose.pose.position.z=start_.z;
          pose.pose.orientation.z=std::sin(yaw/2);pose.pose.orientation.w=std::cos(yaw/2);
          if (initial_) {
            geometry_msgs::PoseWithCovarianceStamped message;message.header=pose.header;message.pose.pose=pose.pose;
            message.pose.covariance[0]=message.pose.covariance[7]=.25;
            message.pose.covariance[35]=std::pow(Ogre::Math::PI/12.,2);publisher_.publish(message);
          } else publisher_.publish(pose);
          deactivate();setStatus(search_ ? "Pose sent. Check the session panel." :
              "Pose published. Check the session's accepted intent marker and planning result.");
          return Render|Finished;
        }
      }
      if (event.leftUp()) { deactivate();setStatus("Heading drag too short or unavailable; nothing submitted."); }
      return Render;
    }
    return 0;
  }
 private:
  struct Terrain { std::string frame;std::vector<Point> cells; };
  void advertise() {
    const auto topic=topic_->getStdString();
    if (publisher_ && topic==published_) return;
    publisher_.shutdown();
    if (initial_) publisher_=node_.advertise<geometry_msgs::PoseWithCovarianceStamped>(topic,1);
    else publisher_=node_.advertise<geometry_msgs::PoseStamped>(topic,1);
    published_=topic;
  }
  void subscribe() {
    const auto topic=ground_topic_->getStdString();
    if (topic==subscribed_) return;
    subscribed_=topic;
    { std::lock_guard<std::mutex> lock(mutex_);terrain_.reset(); }
    subscriber_=node_.subscribe<sensor_msgs::PointCloud2>(topic,1,[this](const sensor_msgs::PointCloud2::ConstPtr& message) {
      auto terrain=std::make_shared<Terrain>();terrain->frame=message->header.frame_id;
      try {
        for (const auto* name : {"x","y","z"}) {
          bool valid=false;
          for (const auto& field : message->fields)
            if (field.name==name && field.datatype==sensor_msgs::PointField::FLOAT32 &&
                field.count==1 && field.offset+sizeof(float)<=message->point_step) valid=true;
          if (!valid) throw std::runtime_error("Expected FLOAT32 XYZ fields");
        }
        if (message->is_bigendian || message->row_step!=message->width*message->point_step ||
            message->data.size()!=size_t(message->row_step)*message->height)
          throw std::runtime_error("Expected a packed little-endian ground cloud");
        sensor_msgs::PointCloud2ConstIterator<float> x(*message,"x"),y(*message,"y"),z(*message,"z");
        terrain->cells.reserve(message->width*message->height);
        for (;x!=x.end();++x,++y,++z)
          if (std::isfinite(*x) && std::isfinite(*y) && std::isfinite(*z)) terrain->cells.push_back({*x,*y,*z});
      } catch (const std::runtime_error& error) {
        ROS_WARN_STREAM("Ground pose tool rejected terrain: " << error.what());terrain->cells.clear();
      }
      std::lock_guard<std::mutex> lock(mutex_);terrain_=terrain;
    });
  }
  bool initial_;
  int search_;
  bool dragging_=false;
  Point start_{};
  std::string frame_,subscribed_,published_;
  ros::NodeHandle node_;
  ros::Publisher publisher_;
  ros::Subscriber subscriber_;
  rviz::StringProperty *topic_,*ground_topic_;
  rviz::FloatProperty* resolution_;
  std::unique_ptr<rviz::Arrow> arrow_;
  std::mutex mutex_;
  std::shared_ptr<const Terrain> terrain_;
};
class GroundGoalTool : public GroundPoseTool { public:GroundGoalTool():GroundPoseTool(false){} };
class TableViewTool : public GroundPoseTool { public:TableViewTool():GroundPoseTool(false,2){} };
class TableParkTool : public GroundPoseTool { public:TableParkTool():GroundPoseTool(false,3){} };
class FollowSearchTool : public GroundPoseTool { public:FollowSearchTool():GroundPoseTool(false,1){} };
class GroundInitialPoseTool : public GroundPoseTool { public:GroundInitialPoseTool():GroundPoseTool(true){} };
class ConfirmInitialPoseTool : public rviz::Tool {
 public:
  void onInitialize() override {
    setName("Confirm Initial Pose");
    publisher_=node_.advertise<std_msgs::Empty>("/social_nav_interactive/confirm_initial_pose",1);
  }
  void activate() override {
    if (publisher_.getNumSubscribers()) {
      publisher_.publish(std_msgs::Empty());
      setStatus("Confirmation requested. Check the session status.");
    } else setStatus("No initial-pose confirmation listener; nothing sent.");
    QTimer::singleShot(0,this,[this]() {
      auto* manager=context_->getToolManager();
      if (manager && manager->getCurrentTool()==this) manager->setCurrentTool(manager->getDefaultTool());
    });
  }
  void deactivate() override {}
 private:
  ros::NodeHandle node_;
  ros::Publisher publisher_;
};

class SessionPanel : public rviz::Panel {
 public:
  explicit SessionPanel(QWidget* parent=nullptr):rviz::Panel(parent) {
    publisher_=node_.advertise<std_msgs::String>("/social_nav_interactive/panel_command",10);
    auto* layout=new QVBoxLayout(this);
    auto* grid=new QGridLayout();layout->addLayout(grid);
    add(grid,"Q 左转","q","adjust",0,0);add(grid,"W 前移","w","adjust",0,1);add(grid,"E 右转","e","adjust",0,2);
    add(grid,"A 左移","a","adjust",1,0);add(grid,"S 后移","s","adjust",1,1);add(grid,"D 右移","d","adjust",1,2);
    auto* confirm=add(grid,"确认实机起点","confirm","confirm",2,0);
    confirm->setToolTip(QString::fromUtf8("请先将点云预览与静态地图对齐。"));
    add(grid,"暂停回放","pause","pause",2,1);add(grid,"继续回放","resume","resume",2,2);
    add(grid,"启动影子导航","shadow_start","shadow_start",3,0);
    add(grid,"停止影子导航","shadow_stop","shadow_stop",3,1);
    add(grid,"标记异常区域","review","review",3,2);
    add(grid,"轮椅使能","arm","arm",4,0);add(grid,"取消目标 / 解除使能","cancel","cancel",4,1);
    add(grid,"退出会话","exit","exit",4,2);
    search_=new QLabel();
    search_->setWordWrap(true);
    grid->addWidget(search_,5,0,1,2);
    cancel_search_=add(grid,"取消搜索点","cancel_search","cancel_search",5,2);
    search_->hide();cancel_search_->hide();
    seating_=new QLabel();
    seating_->setWordWrap(true);
    grid->addWidget(seating_,6,0,1,3);
    clear_t3_=add(grid,"取消 T3 选点","clear_t3","clear_t3",7,0);
    adopt_t3_=add(grid,"采用模型建议","adopt_t3","adopt_t3",7,1);
    follow_motion_=add(grid,"暂停跟随运动","follow_motion","follow_motion",7,2);
    follow_motion_->hide();
    seating_->hide();clear_t3_->hide();adopt_t3_->hide();

    policy_label_=new QLabel(QString::fromUtf8("避让模式待确认"));
    grid->addWidget(policy_label_,8,0);
    add(grid,"通行模式","transit","transit",8,1);
    add(grid,"交互模式","interaction","interaction",8,2);
    auto* maps=new QGridLayout();layout->addLayout(maps);
    static_button_=new QPushButton(QString::fromUtf8("静态地图"));
    local_button_=new QPushButton(QString::fromUtf8("局部地图"));
    navigation_button_=new QPushButton(QString::fromUtf8("导航地图"));
    map_buttons_=new QButtonGroup(this);
    for (auto* button : {static_button_,local_button_,navigation_button_}) {
      button->setCheckable(true);
      button->setEnabled(false);
      map_buttons_->addButton(button);
    }
    maps->addWidget(static_button_,0,0);maps->addWidget(local_button_,0,1);
    maps->addWidget(navigation_button_,0,2);
    connect(static_button_,&QPushButton::clicked,this,[this]() {selectBasemap(MapView::Static);});
    connect(navigation_button_,&QPushButton::clicked,this,[this]() {selectBasemap(MapView::Navigation);});
    connect(local_button_,&QPushButton::clicked,this,[this]() {selectBasemap(MapView::Local);});

    map_legend_=new QLabel(this);
    map_legend_->setTextFormat(Qt::RichText);
    map_legend_->setWordWrap(true);
    map_legend_->hide();
    layout->addWidget(map_legend_);

    auto* status_scroll=new QScrollArea(this);
    status_scroll->setFrameShape(QFrame::NoFrame);
    status_scroll->setWidgetResizable(true);
    auto* status_panel=new QWidget();
    auto* status_layout=new QVBoxLayout(status_panel);
    status_layout->setContentsMargins(0,0,0,0);
    status_scroll->setWidget(status_panel);
    layout->addWidget(status_scroll,1);

    map_source_=new QLabel();map_source_->setTextFormat(Qt::PlainText);
    map_source_->setWordWrap(true);status_layout->addWidget(map_source_);

    status_=new QLabel(QString::fromUtf8("交互会话未连接"));
    status_->setTextFormat(Qt::PlainText);
    status_->setWordWrap(true);status_layout->addWidget(status_);
    playback_=new QLabel();playback_->setWordWrap(true);status_layout->addWidget(playback_);
    shadow_=new QLabel();shadow_->setWordWrap(true);status_layout->addWidget(shadow_);
    chassis_=new QLabel();chassis_->setWordWrap(true);status_layout->addWidget(chassis_);
    addGoalBagControls(status_layout);
    status_layout->addStretch(1);
    panel_subscriber_=node_.subscribe<std_msgs::String>("/social_nav_interactive/panel_state",1,
        [this](const std_msgs::String::ConstPtr& message) {
          const auto object=QJsonDocument::fromJson(QByteArray::fromStdString(message->data)).object();
          QMetaObject::invokeMethod(this,[this,object]() {updateSession(object);},Qt::QueuedConnection);
        });
    reply_subscriber_=node_.subscribe<std_msgs::String>("/social_nav_interactive/panel_reply",10,
        [this](const std_msgs::String::ConstPtr& message) {
          const auto object=QJsonDocument::fromJson(QByteArray::fromStdString(message->data)).object();
          QMetaObject::invokeMethod(this,[this,object]() {updateReply(object);},Qt::QueuedConnection);
        });
    basemap_subscriber_=node_.subscribe<std_msgs::String>("/social_nav_runtime_view/basemap_source",1,
        [this](const std_msgs::String::ConstPtr& message) {
          const auto source=QJsonDocument::fromJson(QByteArray::fromStdString(message->data)).object();
          QMetaObject::invokeMethod(this,[this,source]() {
            basemap_source_=source;
            adoptInitialMapFrame();
            updateBasemapControls();
          },
                                    Qt::QueuedConnection);
        });
    for (const auto key : {"w","a","s","d","q","e"}) {
      auto* shortcut=new QShortcut(QKeySequence(QString::fromLatin1(key)),this);
      shortcut->setContext(Qt::WindowShortcut);
      shortcut->setEnabled(false);
      adjustment_shortcuts_.append(shortcut);
      connect(shortcut,&QShortcut::activated,this,[this,key]() {
        auto* focus=QApplication::focusWidget();
        if (qobject_cast<QLineEdit*>(focus) || qobject_cast<QTextEdit*>(focus) ||
            qobject_cast<QPlainTextEdit*>(focus) || qobject_cast<QAbstractSpinBox*>(focus) ||
            qobject_cast<QComboBox*>(focus)) return;
        if (controls_.value("adjust").toBool() && publisher_.getNumSubscribers()) send(key);
      });
    }
    auto* timer=new QTimer(this);
    connect(timer,&QTimer::timeout,this,[this]() {updateButtons();updateBasemapControls();});
    timer->start(250);
  }
  ~SessionPanel() override {
    panel_subscriber_.shutdown();
    reply_subscriber_.shutdown();
    basemap_subscriber_.shutdown();
  }
  void onInitialize() override {
    manager_ready_=true;
    QTimer::singleShot(0,this,[this]() {adoptInitialMapFrame();updateBasemapControls();});
  }
 private:
  enum class MapView { Static, Local, Navigation };

  QPushButton* add(QGridLayout* grid,const char* title,const char* command,const char* control,int row,int col) {
    auto* button=new QPushButton(QString::fromUtf8(title));grid->addWidget(button,row,col);
    buttons_.append({button,QString::fromLatin1(control)});
    button->setEnabled(false);
    connect(button,&QPushButton::clicked,this,[this,command](){send(command);});
    return button;
  }
  void send(const char* command, QJsonObject request={}, bool goal_bag=false) {
    auto* feedback=goal_bag ? bag_reply_ : status_;
    if (!publisher_.getNumSubscribers()) {
      feedback->setText(QString::fromUtf8("会话不可用，命令未发送。"));
      updateButtons();
      return;
    }
    const auto request_id=QUuid::createUuid().toString(QUuid::WithoutBraces);
    (goal_bag ? pending_bag_request_ : pending_request_)=request_id;
    if (QString::fromLatin1(command)=="transit" || QString::fromLatin1(command)=="interaction") {
      request.insert("session",policy_.value("session"));
      request.insert("epoch",policy_.value("epoch"));
    }
    request.insert("command",QString::fromLatin1(command));
    if (QString::fromLatin1(command)=="follow_motion") {
      request.insert("call_id",follow_call_);
      request.insert("paused",!follow_paused_);
    }
    request.insert("request_id",request_id);
    std_msgs::String message;
    message.data=QJsonDocument(request).toJson(QJsonDocument::Compact).toStdString();
    publisher_.publish(message);
    feedback->setText(goal_bag ? QString::fromUtf8("等待会话确认录包操作。")
                              : QString::fromUtf8("已发送 %1，等待会话确认。").arg(command));
    if (goal_bag) updateGoalBagControls();
    QTimer::singleShot(8000,this,[this,request_id,goal_bag,feedback]() {
      auto& pending=goal_bag ? pending_bag_request_ : pending_request_;
      if (pending!=request_id) return;
      pending.clear();
      feedback->setText(QString::fromUtf8("会话回执超时，操作结果未知。"));
      if (goal_bag) updateGoalBagControls();
    });
  }
  void updateReply(const QJsonObject& object) {
    const auto request_id=object.value("request_id").toString();
    if (request_id.isEmpty() || !object.value("accepted").isBool()) return;
    const bool goal_bag=request_id==pending_bag_request_;
    if (!goal_bag && request_id!=pending_request_) return;
    (goal_bag ? pending_bag_request_ : pending_request_).clear();
    auto* feedback=goal_bag ? bag_reply_ : status_;
    const auto error=object.value("error").toString();
    const auto message=object.value("message").toString();
    if (object.value("accepted").toBool()) feedback->setText(message.isEmpty()?QString::fromUtf8("会话已接收操作"):message);
    else if (error.isEmpty()) feedback->setText(QString::fromUtf8("会话拒绝了操作"));
    else feedback->setText(QString::fromUtf8("操作未接收：")+error);
    if (goal_bag) updateGoalBagControls();
  }
  void updateButtons() {
    const bool connected=publisher_.getNumSubscribers()>0;
    if (!connected && connected_) {
      controls_={};
      pending_request_.clear();
      status_->setText(QString::fromUtf8("交互会话未连接"));
      playback_->clear();
      shadow_->clear();
      shadow_->setToolTip(QString());
      chassis_->clear();
      pending_bag_request_.clear();
      bag_reply_->clear();
      updateGoalBag({});
    }
    if (connected && !connected_) status_->setText(QString::fromUtf8("交互会话已连接"));
    connected_=connected;
    for (const auto& entry : buttons_) entry.first->setEnabled(connected && controls_.value(entry.second).toBool());
    for (auto* shortcut : adjustment_shortcuts_) shortcut->setEnabled(connected && controls_.value("adjust").toBool());
    updateGoalBagControls();
  }
  void updateSession(const QJsonObject& object) {
    if (!object.value("controls").isObject()) return;
    controls_=object.value("controls").toObject();
    policy_=object.value("pedestrian_policy").toObject();
    const auto mode=policy_.value("mode").toString();
    policy_label_->setText(mode.isEmpty() ? QString::fromUtf8("避让模式待确认") :
        policy_.value("pending").isString() ? QString::fromUtf8("避让切换中") :
        mode=="interaction" ? QString::fromUtf8("当前 · 交互") : QString::fromUtf8("当前 · 通行"));
    const auto search=object.value("follow_search").toString();
    search_->setText(search);
    search_->setVisible(!search.isEmpty());
    cancel_search_->setVisible(!search.isEmpty());
    const auto seating=object.value("seating").toString();
    seating_->setText(seating);
    seating_->setVisible(!seating.isEmpty());
    clear_t3_->setVisible(!seating.isEmpty());
    adopt_t3_->setVisible(controls_.contains("adopt_t3"));
    follow_call_=object.value("follow_call_id").toString();
    follow_paused_=object.value("follow_motion_paused").toBool();
    follow_motion_->setVisible(!follow_call_.isEmpty());
    follow_motion_->setText(QString::fromUtf8(follow_paused_ ? "继续跟随" : "暂停跟随运动"));
    const auto playback=object.value("playback_state").toString();
    if (playback=="ended") playback_->setText(QString::fromUtf8("回放已结束，当前画面可用于检查"));
    else if (playback=="paused") playback_->setText(QString::fromUtf8("回放已暂停"));
    else if (playback=="running") playback_->setText(QString::fromUtf8("正在回放"));
    else playback_->clear();
    updateShadow(object.value("shadow_navigation").toObject());
    updateRoutes(object.value("routes").toArray());
    updateGoalBag(object.value("goal_bag").toObject());
    if (!object.value("hardware_enabled").toBool()) chassis_->clear();
    else {
      const auto chassis=object.value("chassis").toObject();
      chassis_->setText(QString::fromUtf8("底盘状态：")+chassis.value("state").toString(QString::fromUtf8("未知"))+
          (chassis.value("status_fresh").toBool() ? QString::fromUtf8("（状态有效）") : QString::fromUtf8("（不可用或过期）")));
    }
    updateButtons();
  }
  void addGoalBagControls(QVBoxLayout* layout) {
    route_box_=new QWidget();
    auto* routes=new QGridLayout(route_box_);
    routes->setContentsMargins(0,0,0,0);
    route_list_=new QComboBox();
    route_list_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    routes->addWidget(route_list_,0,0,1,3);
    int column=0;
    for (const auto* command : {"preview_start","drive_start","drive_end"}) {
      auto* button=new QPushButton(QString::fromUtf8(
          column==0 ? "预览起点" : column==1 ? "导航至起点" : "导航至终点"));
      routes->addWidget(button,1,column++);
      route_buttons_.append({button,QString::fromLatin1(command)});
      connect(button,&QPushButton::clicked,this,[this,command]() {
        const auto id=route_list_->currentData().toString();
        if (id.isEmpty()) return;
        QJsonObject request;
        request.insert("segment_id",id);
        request.insert("stamp_s",ros::Time::now().toSec());
        send(command,request,true);
      });
    }
    layout->addWidget(route_box_);
    updateRoutes({});
    bag_enable_=new QCheckBox(QString::fromUtf8("按目标录包"));
    bag_rgb_=new QCheckBox(QString::fromUtf8("包含 RGB"));
    bag_rgb_->setToolTip(QString::fromUtf8("对下一个选点录包生效。共用 Agent 录包时以 Agent 设置为准。"));
    auto* options=new QGridLayout();
    options->addWidget(bag_enable_,0,0);
    options->addWidget(bag_rgb_,0,1);
    layout->addLayout(options);
    bag_status_=new QLabel();
    bag_status_->setTextFormat(Qt::PlainText);
    bag_status_->setWordWrap(true);
    layout->addWidget(bag_status_);

    bag_segments_=new QComboBox();
    bag_segments_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    bag_segments_->addItem(QString::fromUtf8("暂无已完成的录包"));
    layout->addWidget(bag_segments_);

    auto* actions=new QGridLayout();
    bag_name_=new QLineEdit();
    bag_name_->setPlaceholderText(QString::fromUtf8("新名称"));
    bag_rename_=new QPushButton(QString::fromUtf8("改名"));
    bag_delete_=new QPushButton(QString::fromUtf8("删除"));
    actions->addWidget(bag_name_,0,0);
    actions->addWidget(bag_rename_,0,1);
    actions->addWidget(bag_delete_,0,2);
    layout->addLayout(actions);

    // Inline confirmation keeps the navigation and safety controls accessible.
    bag_confirmation_=new QWidget();
    auto* confirmation=new QGridLayout(bag_confirmation_);
    confirmation->setContentsMargins(0,0,0,0);
    bag_delete_label_=new QLabel();
    bag_delete_label_->setTextFormat(Qt::PlainText);
    bag_delete_label_->setWordWrap(true);
    auto* confirm=new QPushButton(QString::fromUtf8("确认删除"));
    auto* cancel=new QPushButton(QString::fromUtf8("取消删除"));
    confirmation->addWidget(bag_delete_label_,0,0,1,2);
    confirmation->addWidget(confirm,1,0);
    confirmation->addWidget(cancel,1,1);
    layout->addWidget(bag_confirmation_);

    bag_reply_=new QLabel();
    bag_reply_->setTextFormat(Qt::PlainText);
    bag_reply_->setWordWrap(true);
    layout->addWidget(bag_reply_);

    connect(bag_enable_,&QCheckBox::clicked,this,[this](bool checked) {
      send(checked ? "bag_enable" : "bag_disable",{},true);
    });
    connect(bag_rgb_,&QCheckBox::clicked,this,[this](bool checked) {
      send(checked ? "bag_rgb_on" : "bag_rgb_off",{},true);
    });
    connect(bag_segments_,qOverload<int>(&QComboBox::currentIndexChanged),this,[this]() {
      bag_name_->clear();
      bag_delete_id_.clear();
      updateGoalBagControls();
    });
    connect(bag_name_,&QLineEdit::textChanged,this,[this]() {updateGoalBagControls();});
    connect(bag_rename_,&QPushButton::clicked,this,[this]() {
      send("bag_rename",{{"segment_id",bag_segments_->currentData().toString()},
                         {"name",bag_name_->text().trimmed()}},true);
    });
    connect(bag_delete_,&QPushButton::clicked,this,[this]() {
      bag_delete_id_=bag_segments_->currentData().toString();
      bag_delete_label_->setText(QString::fromUtf8("删除录包“%1”？删除后无法恢复。")
                                .arg(bag_segments_->currentText()));
      updateGoalBagControls();
    });
    connect(confirm,&QPushButton::clicked,this,[this]() {
      const auto segment_id=bag_delete_id_;
      bag_delete_id_.clear();
      send("bag_delete",{{"segment_id",segment_id}},true);
    });
    connect(cancel,&QPushButton::clicked,this,[this]() {
      bag_delete_id_.clear();
      updateGoalBagControls();
    });
    connect(route_list_,QOverload<int>::of(&QComboBox::currentIndexChanged),
            this,[this](int){updateGoalBagControls();});
    updateGoalBag({});
    updateGoalBagControls();
  }
  void updateRoutes(const QJsonArray& items) {
    route_box_->setVisible(!items.isEmpty());
    if (routes_==items) return;
    routes_=items;
    const auto selected=route_list_->currentData().toString();
    route_list_->clear();
    route_list_->addItem(QString::fromUtf8("选择历史起终点"));
    for (const auto& value : items) {
      const auto item=value.toObject();
      route_list_->addItem(item.value("label").toString(),item.value("id").toString());
    }
    route_list_->setCurrentIndex(qMax(0,route_list_->findData(selected)));
  }
  static QString goalBagLabel(const QString& id, const QString& name) {
    // Each stored segment ID starts with its UTC creation time, then a UUID.
    if (id.size()==48 && id.at(8)=='_' && id.at(15)=='_') {
      const auto date=QDate::fromString(id.left(8),QStringLiteral("yyyyMMdd"));
      const auto time=QTime::fromString(id.mid(9,6),QStringLiteral("HHmmss"));
      const QDateTime created(date,time,Qt::UTC);
      if (created.isValid()) return QString::fromUtf8("%1 · %2 · %3")
          .arg(created.toLocalTime().toString(QStringLiteral("MM-dd HH:mm:ss")),id.right(8),name);
    }
    return QString::fromUtf8("%1 · %2").arg(id.right(12),name);
  }
  void updateGoalBag(const QJsonObject& bag) {
    const auto items=bag.value("items").toArray();
    if (items!=goal_bag_.value("items").toArray()) {
      const auto selected_id=bag_segments_->currentData().toString();
      const auto selected_label=bag_segments_->currentText();
      const QSignalBlocker block_selection(bag_segments_);
      bag_segments_->clear();
      for (int i=items.size()-1;i>=0;--i) {
        const auto item=items.at(i).toObject();
        const auto id=item.value("id").toString();
        const auto name=item.value("name").toString();
        if (item.value("manageable").toBool() && !id.isEmpty() && !name.isEmpty())
          bag_segments_->addItem(goalBagLabel(id,name),id);
      }
      if (!bag_segments_->count()) bag_segments_->addItem(QString::fromUtf8("暂无已完成的录包"));
      const auto index=bag_segments_->findData(selected_id);
      bag_segments_->setCurrentIndex(index>=0 ? index : 0);
      if (index<0 || selected_label!=bag_segments_->currentText()) {
        bag_delete_id_.clear();
        bag_name_->clear();
      }
    }
    goal_bag_=bag;
    const auto status=bag.value("status").toString();
    QString label=QString::fromUtf8("按目标录包不可用");
    if (status=="disabled") label=QString::fromUtf8("按目标录包已关闭");
    else if (status=="idle") label=QString::fromUtf8("等待接受导航目标");
    else if (status=="preparing") label=QString::fromUtf8("正在准备录包");
    else if (status=="recording") label=QString::fromUtf8("正在录包");
    else if (status=="stopping") label=QString::fromUtf8("等待轮椅停稳");
    else if (status=="finalizing") label=QString::fromUtf8("正在收尾并保存录包");
    else if (status=="saved") label=QString::fromUtf8("录包已保存");
    else if (status=="needs_review") label=QString::fromUtf8("录包结果待检查");
    else if (status=="failed") label=QString::fromUtf8("录包失败");
    const auto message=bag.value("message").toString();
    if (!message.isEmpty() && message!=label) label+='\n'+message;
    bag_status_->setText(label);
  }
  void updateGoalBagControls() {
    const bool enabled=connected_ && goal_bag_.value("available").toBool() && pending_bag_request_.isEmpty();
    route_list_->setEnabled(enabled);
    route_list_->setToolTip(route_list_->currentText());
    for (const auto& entry : route_buttons_)
      entry.first->setEnabled(enabled && route_list_->currentData().isValid() && controls_.value(entry.second).toBool());
    bag_enable_->setEnabled(enabled);
    bag_enable_->setChecked(goal_bag_.value("enabled").toBool());
    bag_rgb_->setEnabled(enabled && bag_enable_->isChecked() && goal_bag_.contains("include_rgb"));
    bag_rgb_->setChecked(goal_bag_.value("include_rgb").toBool());
    const bool has_segment=bag_segments_->currentData().isValid();
    bag_segments_->setToolTip(has_segment ? bag_segments_->currentText() : QString());
    bag_segments_->setEnabled(enabled && has_segment);
    const bool selected=enabled && has_segment;
    if (!selected) bag_delete_id_.clear();
    const bool confirming=selected && !bag_delete_id_.isEmpty();
    bag_confirmation_->setVisible(confirming);
    bag_name_->setEnabled(selected && !confirming);
    bag_rename_->setEnabled(selected && !confirming && !bag_name_->text().trimmed().isEmpty());
    bag_delete_->setEnabled(selected && !confirming);
  }
  void updateShadow(const QJsonObject& shadow) {
    const auto shadow_state=shadow.value("state").toString();
    QString tooltip=shadow.value("reason").toString();
    if (shadow_state=="disabled") shadow_->setText(QString::fromUtf8("影子导航未启动"));
    else if (shadow_state=="preparing") shadow_->setText(QString::fromUtf8("正在准备影子导航"));
    else if (shadow_state=="waiting") shadow_->setText(QString::fromUtf8("影子导航等待前方目标"));
    else if (shadow_state=="unavailable") shadow_->setText(QString::fromUtf8("影子导航不可用"));
    else if (shadow_state=="planning") {
      const auto planning_status=shadow.value("planning_status").toString();
      const auto planning_reason=shadow.value("planning_reason").toString();
      const auto dwa_status=shadow.value("dwa_status").toString();
      const auto dwa_reason=shadow.value("dwa_reason").toString();

      QString reference=QString::fromUtf8("计算中");
      if (planning_status=="reference_ready") reference=QString::fromUtf8("已生成");
      else if (planning_reason=="goal_occupied" || planning_reason=="goal_footprint_occupied")
        reference=QString::fromUtf8("目标位置被占用");
      else if (planning_status=="unavailable" && planning_reason!="waiting_for_background_reference")
        reference=QString::fromUtf8("未生成");

      QString dwa=QString::fromUtf8("等待计算");
      if (dwa_status=="candidate") dwa=QString::fromUtf8("已生成候选轨迹");
      else if (dwa_reason=="reference_has_no_path") dwa=QString::fromUtf8("缺少可用参考路径");
      else if (dwa_status=="unavailable" || !dwa_reason.isEmpty()) dwa=QString::fromUtf8("未生成");
      shadow_->setText(QString::fromUtf8("影子导航\n参考路径：%1\nDWA：%2").arg(reference,dwa));

      QStringList reasons;
      if (!tooltip.isEmpty()) reasons.append(tooltip);
      if (!planning_reason.isEmpty()) reasons.append(QString::fromUtf8("参考路径：")+planning_reason);
      if (!dwa_reason.isEmpty()) reasons.append(QString::fromUtf8("DWA：")+dwa_reason);
      tooltip=reasons.join('\n');
    }
    else shadow_->clear();
    shadow_->setToolTip(tooltip);
  }
  rviz::Display* findDisplay(const QString& name) const {
    if (!manager_ready_) return nullptr;
    auto* root=vis_manager_->getRootDisplayGroup();
    for (int i=0;i<root->numDisplays();++i) {
      auto* display=root->getDisplayAt(i);
      if (display->getName()==name) return display;
    }
    return nullptr;
  }
  void selectBasemap(MapView view) {
    const auto set=[this](const char* name,bool enabled) {
      if (auto* display=findDisplay(name)) display->setEnabled(enabled);
    };
    set("Static map",view!=MapView::Local);
    set("Local map",view==MapView::Local);
    set("Navigation basemap",view==MapView::Navigation);
    set("Navigation search grid",false);
    updateBasemapControls();
  }
  void updateMapLegend(bool show_static,bool show_local,bool show_preview,bool show_search) {
    // Swatches match the RViz point cloud palettes in visualization/surface.py.
    const auto swatch=[](const char* color,const char* label) {
      return QString::fromLatin1("<span style=\"color:%1\">&#9632;</span>&nbsp;%2")
          .arg(QString::fromLatin1(color),QString::fromUtf8(label));
    };
    QStringList entries;
    if (show_static || show_search)
      entries << swatch("#9EA9B4","空闲") << swatch("#CF5D53","占据") << swatch("#707885","未知");
    if (show_static) entries << swatch("#72A0B7","估计地面");
    if (show_search) entries << swatch("#CB974A","条件代价");
    if (show_local) entries << swatch("#72C8C3","局部空闲") << swatch("#F47B63","局部占据")
                           << swatch("#BA9BE5","局部未知");
    if (show_preview) entries << swatch("#72C8C3","新增空闲") << swatch("#F47B63","当前占据")
                             << swatch("#BA9BE5","占据过期");
    const auto legend=entries.join(" &nbsp; ");
    if (map_legend_->text()!=legend) map_legend_->setText(legend);
    map_legend_->setVisible(!entries.isEmpty());
  }
  void adoptInitialMapFrame() {
    const auto fixed_frame=basemap_source_.value("static_frame").toString();
    if (initial_map_frame_seen_ || fixed_frame.isEmpty() || !findDisplay("Static map")) return;
    initial_map_frame_seen_=true;
    // Reconnect only enabled latched layers after the standalone view adopts the asset frame.
    if (vis_manager_->getFixedFrame()=="odom" && fixed_frame!="odom") {
      vis_manager_->setFixedFrame(fixed_frame);
      for (const auto* name : {"Static map","Local map","Navigation basemap","Navigation search grid"}) {
        auto* display=findDisplay(name);
        if (display && display->isEnabled()) {
          display->setEnabled(false);
          display->setEnabled(true);
        }
      }
    }
  }
  void updateBasemapControls() {
    auto* static_map=findDisplay("Static map");
    auto* local=findDisplay("Local map");
    auto* navigation=findDisplay("Navigation basemap");
    auto* search=findDisplay("Navigation search grid");
    if (!basemap_subscriber_.getNumPublishers()) basemap_source_={};
    const bool show_static=static_map && static_map->isEnabled();
    const bool show_local=local && local->isEnabled();
    const bool show_navigation=navigation && navigation->isEnabled();
    const bool show_search=search && search->isEnabled();
    const auto query=basemap_source_.value("search_query_id");
    static_button_->setEnabled(static_map!=nullptr);
    local_button_->setEnabled(local!=nullptr);
    navigation_button_->setEnabled(navigation!=nullptr);
    map_buttons_->setExclusive(false);
    static_button_->setChecked(show_static && !show_local && !show_navigation && !show_search);
    local_button_->setChecked(show_local && !show_static && !show_navigation && !show_search);
    navigation_button_->setChecked(show_navigation && (!static_map || show_static) && !show_local && !show_search);
    map_buttons_->setExclusive(true);

    const bool fused=basemap_source_.value("local_available").toBool();
    const bool mapped=!basemap_source_.value("static_frame").toString().isEmpty();
    const bool mapped_preview=show_navigation && fused && mapped;
    updateMapLegend(show_static,show_local || (show_navigation && fused && !mapped),mapped_preview,show_search);
    QStringList status;
    if (show_search) status << (query.isDouble()
        ? QString::fromUtf8("全局规划栅格 #%1").arg(query.toVariant().toLongLong())
        : QString::fromUtf8("等待下一次全局规划查询"));
    if (mapped_preview && basemap_source_.value("replay_static_baseline").toBool())
      status << QString::fromUtf8("回放预览 · 使用所选静态地图");
    if (show_local && !basemap_source_.value("raw_local_available").toBool())
      status << QString::fromUtf8("等待局部地图");
    if (show_navigation && !fused)
      status << QString::fromUtf8("等待导航地图");
    if (basemap_source_.value("frozen").toBool() && (show_local || show_navigation || show_search))
      status << QString::fromUtf8("回放已暂停");
    const auto source=status.join('\n');
    if (map_source_->text()!=source) map_source_->setText(source);
    map_source_->setVisible(!source.isEmpty());
  }
  ros::NodeHandle node_;
  ros::Publisher publisher_;
  ros::Subscriber panel_subscriber_,reply_subscriber_,basemap_subscriber_;
  QJsonObject controls_,basemap_source_,goal_bag_;
  QList<QPair<QPushButton*,QString>> buttons_;
  QList<QShortcut*> adjustment_shortcuts_;
  QButtonGroup* map_buttons_;
  QPushButton *static_button_,*local_button_,*navigation_button_;
  QLabel *status_,*playback_,*shadow_,*chassis_,*map_source_,*map_legend_,*search_;
  QJsonObject policy_;
  QLabel* policy_label_;
  QLabel* seating_;
  QPushButton *cancel_search_,*clear_t3_,*adopt_t3_;
  QPushButton *follow_motion_;
  QString follow_call_;
  bool follow_paused_=false;
  QCheckBox *bag_enable_, *bag_rgb_;
  QComboBox* bag_segments_;
  QWidget* route_box_;
  QComboBox* route_list_;
  QJsonArray routes_;
  QList<QPair<QPushButton*,QString>> route_buttons_;
  QLineEdit* bag_name_;
  QPushButton *bag_rename_,*bag_delete_;
  QWidget* bag_confirmation_;
  QLabel *bag_status_,*bag_reply_,*bag_delete_label_;
  QString pending_request_,pending_bag_request_,bag_delete_id_;
  bool connected_=false;
  bool manager_ready_=false;
  bool initial_map_frame_seen_=false;
};
} // namespace social_nav_rviz

PLUGINLIB_EXPORT_CLASS(social_nav_rviz::GroundGoalTool,rviz::Tool)
PLUGINLIB_EXPORT_CLASS(social_nav_rviz::TableViewTool,rviz::Tool)
PLUGINLIB_EXPORT_CLASS(social_nav_rviz::TableParkTool,rviz::Tool)
PLUGINLIB_EXPORT_CLASS(social_nav_rviz::FollowSearchTool,rviz::Tool)
PLUGINLIB_EXPORT_CLASS(social_nav_rviz::GroundInitialPoseTool,rviz::Tool)
PLUGINLIB_EXPORT_CLASS(social_nav_rviz::ConfirmInitialPoseTool,rviz::Tool)
PLUGINLIB_EXPORT_CLASS(social_nav_rviz::SessionPanel,rviz::Panel)

// Startup checks use this symbol to detect stale RViz plugins.
extern "C" int social_nav_rviz_session_panel_abi() { return 12; }
