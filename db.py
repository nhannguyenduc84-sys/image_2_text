from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
import json
import re
from pathlib import Path

# Import biến Base và class Book từ file models.py của bạn
from models import Base, Book, Chapter, Lesson, ContentBlock

# ==========================================
# 1. CẤU HÌNH CHUỖI KẾT NỐI (CONNECTION URL)
# ==========================================
DATABASE_URL = "postgresql://postgres:mnng555666@localhost:5432/sgk"

# ==========================================
# 2. KHỞI TẠO ENGINE
# ==========================================
engine = create_engine(DATABASE_URL, echo=True)

# ==========================================
# 3. TẠO BẢNG (MIGRATION)
# ==========================================
print("Đang kiểm tra và tạo các bảng trong Database...")
Base.metadata.create_all(bind=engine)

# ==========================================
# 4. KHỞI TẠO SESSION (PHIÊN LÀM VIỆC)
# ==========================================
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def roman_to_int(s):
    roman_val = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}
    int_val = 0
    s = s.upper().strip()
    for i in range(len(s)):
        if i > 0 and roman_val.get(s[i], 0) > roman_val.get(s[i - 1], 0):
            int_val += roman_val.get(s[i], 0) - 2 * roman_val.get(s[i - 1], 0)
        else:
            int_val += roman_val.get(s[i], 0)
    return int_val or None

def sort_blocks_by_column(blocks):
    """
    Sắp xếp block ưu tiên Cột trái -> Cột phải, sau đó từ trên -> xuống.
    Trang giấy có x ~ 1200. Cột trái thường có x < 600, Cột phải x > 600.
    """
    def get_sort_key(block):
        bbox = block.get("block_bbox", [0, 0, 0, 0])
        x_min, y_min = bbox[0], bbox[1]
        
        # Nếu x_min < 600 -> Thuộc cột trái (0). Ngược lại -> Cột phải (1)
        column_index = 0 if x_min < 600 else 1
        return (column_index, y_min)
    
    return sorted(blocks, key=get_sort_key)

def main():
    db = SessionLocal()

    try:
        # TẠO MỘT OBJECT DỮ LIỆU MỚI
        # Lệnh này tương đương: INSERT INTO books (title, publisher, grade_level) VALUES (...)
        new_book = Book(
            title="Toán 8 - Tập 2 (Kết nối tri thức)", 
            publisher="NXB Giáo dục Việt Nam", 
            grade_level=8
        )
        
        # Thêm object vào hàng chờ
        db.add(new_book)
        
        # Đẩy (commit) dữ liệu lên PostgreSQL
        db.commit()
        
        print("\n✅ Đã chèn dữ liệu cuốn sách thành công!")
        
    except Exception as e:
        # Nếu có lỗi (ví dụ sai kiểu dữ liệu), lập tức thu hồi lệnh để không làm hỏng DB
        db.rollback()
        print(f"\n❌ Lỗi khi lưu vào DB: {e}")
    
    book = db.query(Book).filter_by(title="Toán 8 - Tập 2 (Kết nối tri thức)").first()

    json_path = "D:/Project/Image_to_text/output_sgk/stage_data/page_0004_vietocr_res.json"
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"❌ Không tìm thấy file JSON tại: {json_path}")
        return
    # 3.1 Sắp xếp lại toàn bộ blocks theo đúng quy luật đọc của con người
    raw_blocks = data.get("parsing_res_list", [])
    sorted_blocks = sort_blocks_by_column(raw_blocks)

    # 3.2 Gộp toàn bộ nội dung thành 1 chuỗi duy nhất để xóa ranh giới block
    all_texts = [b.get("block_content", "").strip() for b in sorted_blocks]
    full_text = " ".join(all_texts)
    
    # Lọc bỏ chữ rác đầu trang
    full_text = re.sub(r"(MỤC LỤC|TRANG)", "", full_text, flags=re.IGNORECASE)

    # 3.3 CHẶT CHUỖI KHỔNG LỒ BẰNG REGEX
    # Bắt tất cả các mốc làm ranh giới: Chương, Bài, Luyện tập chung, Bài tập cuối chương, Hoạt động
    split_pattern = r"((?:Chương|Chưng)\s*(?:[IVXLCDM]+)?[\.\:]?|Bài\s+\d+[\.\,:]?|Luyện tập chung|Bài tập cuối chương(?:\s+[IVX]+)?|HOẠT ĐỘNG THỰC HÀNH TRẢI NGHIỆM)"
    
    # re.split sẽ trả về dạng: ['', 'Chương VI.', 'Phân thức đại số...', 'Bài 21.', 'Phân thức...']
    parts = re.split(split_pattern, full_text, flags=re.IGNORECASE)
    current_chapter = None
    print("Đang bóc tách chuỗi gộp và đẩy vào Database...\n" + "-"*40)
   
    for i in range(1, len(parts), 2):
        marker = parts[i].strip()
        text_part = parts[i+1].strip() if (i+1) < len(parts) else ""
        text_part = re.sub(r"^[\.\:\,]\s*", "", text_part)

        # --- LUỒNG 1: NẾU LÀ CHƯƠNG BÌNH THƯỜNG ---
        if re.match(r"^(Chương|Chưng)", marker, re.IGNORECASE):
            num_match = re.search(r"([IVX]+)", marker, re.IGNORECASE)
            chap_num = roman_to_int(num_match.group(1)) if num_match else None
            
            # Tên chương là phần text_part nằm ở đằng sau
            current_chapter = Chapter(book_id=book.id, chapter_number=chap_num, title=text_part)
            db.add(current_chapter)
            db.flush() 
            print(f"\n📖 CHƯƠNG {chap_num if chap_num else '?'}: {text_part}")

        # --- LUỒNG 2: NẾU LÀ MỤC ĐẶC BIỆT (TÍNH LÀ 1 CHƯƠNG) ---
        elif re.match(r"^(HOẠT ĐỘNG|BÀI TẬP ÔN TẬP|BẢNG)", marker, re.IGNORECASE):
            # Lấy chính bản thân cái Marker làm Tên Chương
            current_chapter = Chapter(book_id=book.id, chapter_number=None, title=marker)
            db.add(current_chapter)
            db.flush()
            print(f"\n📖 CHƯƠNG Đặc biệt: {marker}")
            
            if text_part:
                if text_part.isdigit():
                    # Ví dụ: marker="BẢNG TRA CỨU...", text_part="138"
                    lesson = Lesson(chapter_id=current_chapter.id, lesson_number=None, title=marker, start_page=int(text_part))
                    db.add(lesson)
                    print(f"   📌 Phụ lục: {marker} (Trang {text_part})")
                else:
                    # Nếu text_part chứa 1 chùm các bài thực hành, dùng Regex tách ra dựa vào vị trí của SỐ TRANG
                    matches = list(re.finditer(r"(.+?)\s+(\d+)\b", text_part))
                    if matches:
                        for m in matches:
                            act_title = m.group(1).strip()
                            act_page = int(m.group(2))
                            lesson = Lesson(chapter_id=current_chapter.id, lesson_number=None, title=act_title, start_page=act_page)
                            db.add(lesson)
                            print(f"   📌 Hoạt động: {act_title} (Trang {act_page})")
                    else:
                        # Rút kinh nghiệm, lỡ regex không bắt được thì lưu cả cục
                        lesson = Lesson(chapter_id=current_chapter.id, lesson_number=None, title=text_part, start_page=None)
                        db.add(lesson)

        # --- LUỒNG 3: NẾU LÀ BÀI HỌC (Thuộc Chương bình thường) ---
        elif current_chapter:
            if text_part.isdigit():
                lesson_title = ""
                page = int(text_part)
            else:
                page_match = re.search(r"(.*?)\s+(\d+)$", text_part)
                if page_match:
                    lesson_title = page_match.group(1).strip()
                    page = int(page_match.group(2))
                else:
                    lesson_title = text_part
                    page = None
                
            if re.match(r"^Bài\s+\d+", marker, re.IGNORECASE):
                les_num = int(re.search(r"(\d+)", marker).group(1))
                lesson = Lesson(chapter_id=current_chapter.id, lesson_number=les_num, title=lesson_title, start_page=page)
                db.add(lesson)
                print(f"   📝 Bài {les_num}: {lesson_title} (Trang {page})")
            else:
                full_title = f"{marker} {lesson_title}".strip()
                lesson = Lesson(chapter_id=current_chapter.id, lesson_number=None, title=full_title, start_page=page)
                db.add(lesson)
                print(f"   📌 Mục phụ: {full_title} (Trang {page})")

    try:
        db.commit()
        print("-" * 40 + "\n✅ Đã import toàn bộ mục lục vào Database chuẩn xác!")
    except Exception as e:
        db.rollback()
        print(f"❌ Lỗi: {e}")
    finally:
        db.close()

if __name__ == "__main__":
    main()