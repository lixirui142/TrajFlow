import os
import re

def generate_yaml_configs():

    # === 路径配置 ===
    # Python 配置文件所在的目录
    py_config_dir = 'navsim/agents/diffusiondrive'
    
    # YAML 文件所在的目录 (也是模板所在的目录)
    yaml_output_dir = 'navsim/planning/script/config/common/agent'
    
    # 模板 YAML 文件名
    template_filename = 'reward_dp_agent_v6.yaml'
    template_path = os.path.join(yaml_output_dir, template_filename)

    # === 检查路径是否存在 ===
    if not os.path.exists(py_config_dir):
        print(f"错误: 找不到 Python 配置目录: {py_config_dir}")
        return
    if not os.path.exists(template_path):
        print(f"错误: 找不到模板 YAML 文件: {template_path}")
        return

    # 读取模板内容
    with open(template_path, 'r', encoding='utf-8') as f:
        template_content = f.read()

    # === 正则表达式 ===
    # 用于匹配 Python 配置文件名并提取 exp_name
    # 格式: transfuser_config_reward_dp_v6_{exp_name}.py
    file_pattern = re.compile(r'transfuser_config_reward_dp_v6_(.+)\.py$')

    # 需要替换的目标字符串 (原始 import 路径)
    target_search_str = "navsim.agents.diffusiondrive.transfuser_config_reward_dp_v6.TransfuserConfig"

    # 遍历 Python 配置目录
    count_created = 0
    count_skipped = 0

    print(f"正在扫描目录: {py_config_dir} ...")

    for filename in os.listdir(py_config_dir):
        match = file_pattern.match(filename)
        
        # 如果文件名符合模式
        if match:
            exp_name = match.group(1)
            
            # 排除掉原始的基础文件（如果有的话，避免 exp_name 为空或其他非预期的匹配）
            if not exp_name: 
                continue

            # 构造新的 YAML 文件名
            new_yaml_filename = f"reward_dp_agent_v6_{exp_name}.yaml"
            new_yaml_path = os.path.join(yaml_output_dir, new_yaml_filename)

            # 检查 YAML 是否已存在
            if os.path.exists(new_yaml_path):
                # print(f"[跳过] 已存在: {new_yaml_filename}")
                count_skipped += 1
                continue

            # === 生成新内容 ===
            # 构造新的 import 路径
            new_target_str = f"navsim.agents.diffusiondrive.transfuser_config_reward_dp_v6_{exp_name}.TransfuserConfig"
            
            # 执行替换
            new_content = template_content.replace(target_search_str, new_target_str)

            # 简单的验证：确保替换成功了
            if new_target_str not in new_content:
                print(f"[警告] 在文件 {new_yaml_filename} 中替换失败，请检查模板中的缩进或字符串是否完全匹配。")
            
            # 写入新文件
            with open(new_yaml_path, 'w', encoding='utf-8') as f_out:
                f_out.write(new_content)
            
            print(f"[新建] {new_yaml_filename}")
            count_created += 1

    print("-" * 30)
    print(f"处理完成。新建: {count_created} 个, 跳过(已存在): {count_skipped} 个。")

if __name__ == "__main__":
    generate_yaml_configs()