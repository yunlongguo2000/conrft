# Source the setup.bash file for the second ROS workspace
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libffi.so.7

source /opt/ros/noetic/setup.bash
source ~/zfk/dual_ur/devel/setup.bash

# Change the ROS master URI to a different port
export ROS_MASTER_URI=http://localhost:11311

# Run the second instance of franka_server.py in the background
python3 right_ur_server.py \
    --right_reset_joint_target=0.0,0.0,0.0,-1.9,0.0,2.0,0.0 \
    --right_flask_url=127.0.0.2 \
    --ros_port=11511