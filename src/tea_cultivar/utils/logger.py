import os
import sys
import logging
from datetime import datetime

def setup_logger(name, log_dir, level=logging.INFO):
    """
    设置日志记录器，同时输出到控制台和文件
    
    Args:
        name: 日志记录器名称
        log_dir: 日志存储目录
        level: 日志级别
    
    Returns:
        logger: 日志记录器对象
    """
    # 创建日志目录
    os.makedirs(log_dir, exist_ok=True)
    
    # 创建日志记录器
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    
    # 如果已经有处理器，则不重复添加
    if logger.handlers:
        return logger
    
    # 创建格式化器
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # 创建控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)
    console_handler.encoding = 'utf-8'  # 明确设置编码为UTF-8
    
    # 创建文件处理器
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'{timestamp}.log')
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setFormatter(formatter)
    file_handler.setLevel(level)
    
    # 添加处理器到日志记录器
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    
    return logger 