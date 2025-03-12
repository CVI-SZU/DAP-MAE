import os
def update_files_with_labels(file_input, file_output, folder_output, required_count=6):
    """
    更新已有的文件路径，添加表情标签，同时过滤掉不满足文件数量要求的子文件夹。

    :param file_input: 原始文件路径（files_with_e.txt）
    :param file_output: 更新后的文件路径（带标签）
    :param folder_output: 更新后的子文件夹名称文件（folders_with_e.txt）
    :param required_count: 每个子文件夹中需要的文件数量
    """
    # 表情标签映射
    emotion_labels = {
        "DISGUST": 0,
        "SURPRISE": 1,
        "ANGER": 2,
        "HAPPY": 3,
        "SADNESS": 4,
        "FEAR": 5
    }
    
    folder_file_map = {}  # 用于统计每个子文件夹中符合条件的文件数量及其路径

    # 读取原始文件
    with open(file_input, "r") as f:
        lines = f.readlines()
    
    for line in lines:
        line = line.strip()
        if not line:  # 跳过空行
            continue
        
        folder_name = os.path.basename(os.path.dirname(line))  # 获取子文件夹名称
        for emotion, label in emotion_labels.items():
            if emotion in os.path.basename(line):  # 匹配文件名中的表情
                if folder_name not in folder_file_map:
                    folder_file_map[folder_name] = []  # 初始化子文件夹的文件列表
                folder_file_map[folder_name].append(f"{line} {label}")  # 添加文件路径及标签
                break

    # 过滤掉不满足文件数量要求的子文件夹
    filtered_files = []
    valid_folders = []
    for folder_name, files in folder_file_map.items():
        if len(files) == required_count:
            filtered_files.extend(files)
            valid_folders.append(folder_name)

    # 保存更新后的文件路径（带标签）
    with open(file_output, "w") as f:
        for file_path in filtered_files:
            f.write(file_path + "\n")
    
    # 保存更新后的子文件夹名称
    with open(folder_output, "w") as f:
        for folder_name in sorted(valid_folders):  # 按字母排序保存
            f.write(folder_name + "\n")
    
    print(f"共找到 {len(filtered_files)} 个文件（带标签），已保存到 {file_output}。")
    print(f"共找到 {len(valid_folders)} 个符合条件的子文件夹，已保存到 {folder_output}。")

# 示例使用
file_input = "files_with_e.txt"  # 之前生成的文件
file_output = "files_with_labels.txt"  # 更新后的文件路径及标签
folder_output = "folders_with_e_updated.txt"  # 更新后的子文件夹名称文件

update_files_with_labels(file_input, file_output, folder_output)