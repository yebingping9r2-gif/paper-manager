# utils/pdf_parser.py
import pdfplumber
from config.logger import logger
from utils.exceptions import PaperManagerError

def extract_text_from_pdf(file_path: str) -> str:
    """
    从PDF文件中提取纯文本
    :param file_path: PDF文件本地绝对路径
    :return: 提取后的完整文本字符串
    """
    try:
        logger.info(f"开始解析PDF: {file_path}")
        full_text = ""
        
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    full_text += page_text + "\n\n"
        
        logger.info(f"PDF解析完成，共{len(pdf.pages)}页，文本长度{len(full_text)}字符")
        return full_text.strip()

    except Exception as e:
        logger.error(f"PDF解析失败: {str(e)}")
        raise PaperManagerError(f"PDF文件解析失败：{str(e)}")
