cmake_minimum_required(VERSION 3.8)
project(bangboo_body)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(OpenCV REQUIRED)
find_package(ALSA REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/BodyMotorCommand.msg"
  "msg/BodyMotorControl.msg"
  "msg/BodyMotorState.msg"
  "msg/BodyHeadPose.msg"
  DEPENDENCIES builtin_interfaces std_msgs
)

add_executable(dm_motors_node src/dm_motors_node.cpp)
ament_target_dependencies(dm_motors_node rclcpp std_msgs)
rosidl_get_typesupport_target(cpp_typesupport_target ${PROJECT_NAME} "rosidl_typesupport_cpp")
target_link_libraries(dm_motors_node "${cpp_typesupport_target}")

add_executable(body_control_node src/body_control_node.cpp)
ament_target_dependencies(body_control_node rclcpp std_msgs)
target_link_libraries(body_control_node "${cpp_typesupport_target}")

add_executable(ear_servo_control_node src/ear_servo_control_node.cpp)
ament_target_dependencies(ear_servo_control_node rclcpp std_msgs)
target_link_libraries(ear_servo_control_node "${cpp_typesupport_target}")

add_executable(ear_servo_timeout_test src/ear_servo_timeout_test.cpp)

add_executable(body_motion_node src/body_motion_node.cpp)
ament_target_dependencies(body_motion_node rclcpp std_msgs)
target_link_libraries(body_motion_node "${cpp_typesupport_target}")

add_executable(esp32_serial_node src/esp32_serial_node.cpp)
ament_target_dependencies(esp32_serial_node rclcpp std_msgs)
target_include_directories(esp32_serial_node PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(esp32_serial_node ${OpenCV_LIBS})

add_executable(raspi_audio_node src/raspi_audio_node.cpp)
ament_target_dependencies(raspi_audio_node rclcpp std_msgs)
target_include_directories(raspi_audio_node PRIVATE ${ALSA_INCLUDE_DIRS})
target_link_libraries(raspi_audio_node ${ALSA_LIBRARIES})

add_executable(camera_node src/camera_node.cpp)
ament_target_dependencies(camera_node rclcpp std_msgs sensor_msgs)
target_include_directories(camera_node PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(camera_node ${OpenCV_LIBS})

add_executable(bangboo_upper_computer_node src/bangboo_upper_computer_node.cpp)
ament_target_dependencies(bangboo_upper_computer_node rclcpp std_msgs)

install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)

install(TARGETS
  dm_motors_node
  body_control_node
  ear_servo_control_node
  ear_servo_timeout_test
  body_motion_node
  esp32_serial_node
  raspi_audio_node
  camera_node
  bangboo_upper_computer_node
  DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/body_motion_keyboard_control.py
  scripts/body_motion_runtime.py
  scripts/yaw_sine_test.py
  scripts/motor_sine_test.py
  scripts/bangboo_usb_autoconnect.py
  scripts/hardware_metrics_collector.py
  scripts/hardware_metrics_core.py
  scripts/hardware_event_collector.py
  scripts/body_motor_data_collector.py
  scripts/ear_motion_data_collector.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
