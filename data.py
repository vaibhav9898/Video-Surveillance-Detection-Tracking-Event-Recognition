import kagglehub

dataset_path = kagglehub.dataset_download(
    "wenhoujinjust/mot-17",
    output_dir="/home1/vaibhav/Project/mot17_data"
)

print("Downloaded to:", dataset_path)