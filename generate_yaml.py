import os
import re
import argparse

def generate_yaml_configs():
    # === 1. 解析命令行参数 ===
    parser = argparse.ArgumentParser(description="自动根据 Python 实验配置生成对应的 YAML 文件")
    parser.add_argument('--version', type=str, default='v6', 
                        help='实验版本号 (例如: v6, v7, v8)，默认为 v6')
    args = parser.parse_args()
    version = args.version

    print(f"=== 开始处理版本: {version} ===")

    # === 2. 路径配置 (使用 version 变量) ===
    # Python 配置文件所在的目录
    py_config_dir = 'navsim/agents/diffusiondrive'
    
    # YAML 文件所在的目录 (也是模板所在的目录)
    yaml_output_dir = 'navsim/planning/script/config/common/agent'
    
    # 模板 YAML 文件名 (例如: reward_dp_agent_v6.yaml)
    template_filename = f'reward_dp_agent_{version}.yaml'
    template_path = os.path.join(yaml_output_dir, template_filename)

    # === 3. 检查路径和模板是否存在 ===
    if not os.path.exists(py_config_dir):
        print(f"错误: 找不到 Python 配置目录: {py_config_dir}")
        return
    if not os.path.exists(template_path):
        print(f"错误: 找不到模板 YAML 文件: {template_path}")
        print(f"请确保存在基础模板文件: {template_filename}")
        return

    # 读取模板内容
    with open(template_path, 'r', encoding='utf-8') as f:
        template_content = f.read()

    # === 4. 定义匹配和替换逻辑 ===
    # 正则表达式: 匹配 transfuser_config_reward_dp_{version}_{exp_name}.py
    # re.escape(version) 用于确保版本号中有特殊字符也能正常处理
    pattern_str = rf'transfuser_config_reward_dp_{re.escape(version)}_(.+)\.py$'
    file_pattern = re.compile(pattern_str)

    # 需要替换的原始 import 路径 (模板中的 target)
    # 例如: navsim.agents.diffusiondrive.transfuser_config_reward_dp_v6.TransfuserConfig
    target_search_str = f"navsim.agents.diffusiondrive.transfuser_config_reward_dp_{version}.TransfuserConfig"

    # 检查模板中是否包含我们要替换的字符串，防止模板格式不对
    if target_search_str not in template_content:
        print(f"警告: 模板 {template_filename} 中未找到预期的 target 字符串:")
        print(f"  查找内容: {target_search_str}")
        print("  脚本可能无法正确替换 Config 路径，请检查模板文件。")
        # 这里不 return，继续执行以便查看是否是其它问题，但通常这是个错误信号

    count_created = 0
    count_skipped = 0

    print(f"正在扫描目录: {py_config_dir} ...")

    # === 5. 遍历并生成 ===
    for filename in os.listdir(py_config_dir):
        match = file_pattern.match(filename)
        
        if match:
            exp_name = match.group(1)
            
            if not exp_name: continue

            # 构造新的 YAML 文件名: reward_dp_agent_{version}_{exp_name}.yaml
            new_yaml_filename = f"reward_dp_agent_{version}_{exp_name}.yaml"
            new_yaml_path = os.path.join(yaml_output_dir, new_yaml_filename)

            # 检查 YAML 是否已存在
            if os.path.exists(new_yaml_path):
                # print(f"[跳过] 已存在: {new_yaml_filename}")
                count_skipped += 1
                continue

            # 构造新的 import 路径
            # 例如: navsim.agents.diffusiondrive.transfuser_config_reward_dp_v6_exp1.TransfuserConfig
            new_target_str = f"navsim.agents.diffusiondrive.transfuser_config_reward_dp_{version}_{exp_name}.TransfuserConfig"
            
            # 执行替换
            new_content = template_content.replace(target_search_str, new_target_str)

            # 写入新文件
            with open(new_yaml_path, 'w', encoding='utf-8') as f_out:
                f_out.write(new_content)
            
            print(f"[新建] {new_yaml_filename} (对应 exp_name: {exp_name})")
            count_created += 1

    print("-" * 30)
    print(f"版本 {version} 处理完成。新建: {count_created} 个, 跳过: {count_skipped} 个。")

if __name__ == "__main__":
    generate_yaml_configs()