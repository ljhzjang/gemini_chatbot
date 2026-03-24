import fitz  # PyMuPDF
from langchain_core.documents import Document
from langchain_community.document_loaders.base import BaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def extract_text_from_pdf(file_path):
    """
    PyMuPDF를 사용하여 PDF 내의 모든 텍스트를 페이지별로 추출합니다.
    """
    try:
        doc = fitz.open(file_path)
    except Exception as e:
        raise ValueError(f"{file_path}를 열 수 없습니다: {e}")
        
    text_list = []
    
    for page in doc:
        # 각 페이지에서 텍스트를 추출 (깨끗한 텍스트를 위해 "text" 옵션 사용)
        page_text = page.get_text("text")
        if page_text.strip():
            text_list.append(page_text)
            
    doc.close()
    return "\n\n".join(text_list)

class PdfLoader(BaseLoader):
    def __init__(self, file_path: str):
        self.file_path = file_path

    def load(self):
        # 기존 HWP 로더와 동일한 방식으로 LangChain Document 객체 생성
        text = extract_text_from_pdf(self.file_path)
        metadata = {"source": self.file_path}
        return [Document(page_content=text, metadata=metadata)]

# ----------------- 실행 테스트 -----------------
if __name__ == "__main__":
    # 2026년 기준 공고문 예시 파일명
    file_name = "./srcdata/2026년도_전통시장_지원사업_공고문.pdf" 
    
    try:
        print(f"[{file_name}] PDF 데이터 분석 및 텍스트 추출 중...")
        loader = PdfLoader(file_name)
        documents = loader.load()
        
        # 텍스트 분할 (기존 설정 유지)
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        docs = text_splitter.split_documents(documents)
        
        print(f"성공! 총 {len(docs)}개의 조각으로 분할되었습니다.\n")
        print("--- 추출된 텍스트 미리보기 (첫 번째 조각) ---")
        if docs:
            print(docs[0].page_content)
        
    except FileNotFoundError:
        print("파일을 찾을 수 없습니다.")
    except Exception as e:
        print(f"오류가 발생했습니다: {e}")