import psycopg2
from datetime import datetime, time

# Cấu hình kết nối
conn = psycopg2.connect(
    host="localhost",
    database="diemdanh",
    user="face",
    password="face",
    port="5430",
)

# Tạo một đối tượng con trỏ để thực thi các câu lệnh SQL
cur = conn.cursor()

# Danh sách mẫu cho các cột
masv_options = ['1771020189', '1771020545', '1771020760']  # Dựa trên dữ liệu DiemDanh
macahoc_list = ['CH006', 'CH007', 'CH008', 'CH009', 'CH010']  # Dựa trên các bản ghi mới trong cahoc

# Thêm dữ liệu vào bảng sv_ch
try:
    # Chèn dữ liệu
    for i in range(len(macahoc_list)):
        masv = masv_options[i % len(masv_options)]  # Lặp lại masv nếu cần
        macahoc = macahoc_list[i]
        
        # Chèn bản ghi
        insert_query = """
            INSERT INTO sv_ch (masv, macahoc)
            VALUES (%s, %s)
        """
        cur.execute(insert_query, (masv, macahoc))
        print(f"Đã thêm bản ghi vào sv_ch: masv={masv}, macahoc={macahoc}")

    conn.commit()
    print("Đã chèn thành công dữ liệu vào bảng sv_ch!")

except psycopg2.Error as e:
    print(f"Lỗi khi chèn dữ liệu: {e}")
    conn.rollback()  # Hoàn tác nếu có lỗi

finally:
    # Kiểm tra dữ liệu sau khi chèn
    cur.execute("SELECT * FROM sv_ch")
    rows = cur.fetchall()
    print("\nDanh sách các bản ghi trong bảng sv_ch sau khi chèn:")
    for row in rows:
        print(row)

    # Đóng con trỏ và kết nối
    cur.close()
    conn.close()