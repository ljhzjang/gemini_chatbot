import csv
from langchain_core.documents import Document
from langchain_community.document_loaders.base import BaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def extract_text_from_csv(file_path):
    """
    CSV 파일의 각 행을 읽어 '컬럼명: 값' 형태의 텍스트로 변환합니다.
    """
    rows_text = []
    # 한글 깨짐 방지를 위해 utf-8-sig 또는 cp949 시도
    encodings = ['utf-8-sig', 'cp949', 'utf-8']
    
    for encoding in encodings:
        try:
            with open(file_path, mode='r', encoding=encoding) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # 한 행의 데이터를 "컬럼1: 값1, 컬럼2: 값2..." 형태로 결합
                    row_str = ", ".join([f"{k}: {v}" for k, v in row.items() if v])
                    rows_text.append(row_str)
                break # 성공 시 루프 탈출
        except (UnicodeDecodeError, LookupError):
            continue
            
    return "\n".join(rows_text)

class CsvLoader(BaseLoader):
    def __init__(self, file_path: str):
        self.file_path = file_path

    def load(self):
        # 텍스트 추출 및 Document 객체 생성 (기존 인터페이스 유지)
        text = extract_text_from_csv(self.file_path)
        metadata = {"source": self.file_path}
        return [Document(page_content=text, metadata=metadata)]

# ----------------- 실행 테스트 -----------------
if __name__ == "__main__":
    # 강북구 제조업체 데이터 예시
    file_name = "서울특별시 강북구 제조업체 등록현황_20250815.csv" 
    
    try:
        print(f"[{file_name}] CSV 데이터 로드 중...")
        loader = CsvLoader(file_name)
        documents = loader.load()
        
        # CSV는 행 단위 데이터이므로 chunk_overlap을 적게 설정하는 것이 좋습니다.
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        docs = text_splitter.split_documents(documents)
        
        print(f"성공! 총 {len(docs)}개의 텍스트 청크가 생성되었습니다.\n")
        print("--- 데이터 미리보기 (첫 번째 청크) ---")
        if docs:
            print(docs[0].page_content[:500] + "...")
            
    except Exception as e:
        print(f"오류가 발생했습니다: {e}")