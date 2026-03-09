python test_student_depth.py \
    --teacher_model /data/model \
    --student_model /data/vggt-main/student_epoch_024.pt \
    --teacher_device cuda:4 \
    --student_device cuda:5 \
    --image_folder /data/vggt-main/examples/llff_flower/images \
    --port 8084 \
    --conf_threshold 30.0
