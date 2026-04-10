import os
import fitz  # pymupdf

# ========================================
# ⚙️  CẤU HÌNH - SỬA TẠI ĐÂY
# ========================================
PDF_FILE = "sgktoan8.pdf"  # Đường dẫn file PDF (sửa thành tên file của bạn)
OUTPUT_FOLDER = "output"  # Tên folder lưu ảnh PNG
# ========================================

def pdf_to_png(pdf_path, output_folder):
    """
    Chuyển đổi từng trang PDF thành ảnh PNG
    
    Args:
        pdf_path: Đường dẫn đến file PDF
        output_folder: Folder lưu các ảnh PNG
    """
    
    # Kiểm tra file PDF tồn tại
    if not os.path.exists(pdf_path):
        print(f"❌ Lỗi: File '{pdf_path}' không tồn tại")
        print(f"   Vui lòng đặt file PDF trong cùng thư mục với script hoặc sửa 'PDF_FILE'")
        return
    
    # Tạo folder output nếu chưa có
    os.makedirs(output_folder, exist_ok=True)
    
    # Mở PDF
    try:
        pdf_document = fitz.open(pdf_path)
        total_pages = pdf_document.page_count
        print(f"📄 Đang xử lý: {pdf_path}")
        print(f"📊 Tổng số trang: {total_pages}")
        print()
        
        # Duyệt từng trang
        for page_num in range(total_pages):
            # Lấy trang
            page = pdf_document[page_num]
            
            # Render trang thành ảnh (zoom 2x để chất lượng cao)
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            
            # Tạo tên file
            image_filename = f"page_{page_num + 1:04d}.png"
            image_path = os.path.join(output_folder, image_filename)
            
            # Lưu ảnh
            pix.save(image_path)
            print(f"✅ Trang {page_num + 1}/{total_pages} -> {image_filename}")
        
        pdf_document.close()
        print(f"\n✨ Hoàn thành! Các ảnh đã được lưu vào folder: {output_folder}")
        
    except Exception as e:
        print(f"❌ Lỗi khi xử lý PDF: {str(e)}")

if __name__ == "__main__":
    print("🚀 PDF to PNG Converter")
    print("=" * 50)
    pdf_to_png(PDF_FILE, OUTPUT_FOLDER)
