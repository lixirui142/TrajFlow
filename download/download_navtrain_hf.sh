
download_file_in_pane() {
    url=$1
    filename=$2
    echo Downloading $url as $filename...
    # aria2c -x 16 -s 64 -j 8 -d ./tmp_download -o $filename $url
    # aria2c -c --max-tries=0 --retry-wait=10 -x 5 -s 16 -j 8 -d ./tmp_download -o $filename $url
    # aria2c --check-certificate=false -c --max-tries=0 --retry-wait=10 -x 1 -s 5 -j 8 -d ./tmp_download -o $filename $url
    until aria2c --check-certificate=false -c --max-tries=0 --retry-wait=10 -x 1 -s 5 -j 8 -d ./tmp_download -o $filename $url
    do
        # 如果 aria2c 失败退出 (返回非0)，循环会执行这里的代码
        echo "Aria2c failed with exit code $?. This is likely a network error."
        echo "Retrying in 30 seconds..."
        sleep 30  # 休息 30 秒，给网络/防火墙一个“冷静期”
    done
}

for split in {1..32}; do
    file_name_current="navtrain_current_${split}.tgz"
    # file_name_history="navtrain_history_${split}.tgz"
    download_file_in_pane "https://hf-mirror.com/datasets/OpenDriveLab/OpenScene/resolve/main/navsim/navtrain_current_${split}.tgz" "$file_name_current"
    # download_file_in_pane "https://hf-mirror.com/datasets/OpenDriveLab/OpenScene/resolve/main/navsim/navtrain_history_${split}.tgz" "$file_name_history"
done