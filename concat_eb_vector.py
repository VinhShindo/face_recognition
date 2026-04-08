import cv2
import numpy as np
import insightface
import os
from insightface.app.common import Face
from sklearn.metrics.pairwise import cosine_similarity

# detector = insightface.model_zoo.get_model("C:/Users/Admin/.insightface/models/buffalo_l/det_10g.onnx")
# detector.prepare(ctx_id=-1, input_size=(640, 640))
# model = insightface.model_zoo.get_model("C:/Users/Admin/.insightface/models/buffalo_l/w600k_r50.onnx")
# model.prepare(ctx_id=-1, input_size=(640, 640))

detector = insightface.model_zoo.get_model("/home/nckh/.insightface/models/buffalo_l/det_10g.onnx",
                                               providers=['CUDAExecutionProvider'], provider_options=[{"device_id": str(0)}])
detector.prepare(ctx_id=1, input_size=(640, 640))

model = insightface.model_zoo.get_model("/home/nckh/.insightface/models/buffalo_l/w600k_r50.onnx",
                                            providers=['CUDAExecutionProvider'], provider_options=[{"device_id": str(0)}])
model.prepare(ctx_id=1, input_size=(640, 640))

folder_path = 'NguyenPhuc/my_img'

def get_embedding_from_img_path(file_path):
    
    rgb_img = cv2.cvtColor(cv2.imread(file_path), cv2.COLOR_BGR2RGB)
    bboxes, kpss = detector.detect(rgb_img)

    for i, bbox in enumerate(bboxes):
        if len(bbox) == 0:
            continue

        bb = bbox[0:4]
        det_score = bbox[4]
        kps = kpss[i] if kpss is not None else None
        
        face = Face(bbox=bb, kps=kps, det_score=det_score)
        embedding = model.get(rgb_img, face)
        return embedding

# def calculate_weights(embeddings):
#     # Chuyển đổi danh sách embeddings thành mảng NumPy
#     norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
#     normalized_embeddings = embeddings / norms  # Chuẩn hóa

#     # Tính toán ma trận tương đồng cosine
#     sim_matrix = cosine_similarity(normalized_embeddings)
    
#     # Tính trọng số dựa trên độ tương đồng (giảm trọng số cho các embedding có độ tương đồng thấp)
#     weights = sim_matrix.sum(axis=1)
#     weights = weights / weights.sum()  # Chuẩn hóa trọng số

#     return weights  

# def weighted_average(embeddings, weights):
#     return np.average(embeddings, axis=0, weights=weights)

def softmax(x, axis=1):
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))  # Tránh tràn số trong exp
    return e_x / np.sum(e_x, axis=axis, keepdims=True)

def compute_attention_weights(embeddings):
    # Chuẩn hóa embeddings
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized_embeddings = embeddings / norms
    
    # Tính toán ma trận tương đồng cosine
    sim_matrix = np.dot(normalized_embeddings, normalized_embeddings.T)
    
    # Tính toán trọng số chú ý cho từng vector
    e_values = []
    for i in range(sim_matrix.shape[0]):
        # Sử dụng LeakyReLU cho các giá trị e
        e_i = np.where(sim_matrix[i] > 0, sim_matrix[i], 0.2 * sim_matrix[i])  # Hàm LeakyReLU
        e_values.append(e_i)
    
    # Chuyển đổi thành mảng NumPy
    e_values = np.array(e_values)
    
    # Tính trọng số chú ý
    attention_weights = np.exp(e_values) / np.sum(np.exp(e_values), axis=1, keepdims=True) # SỦ DỤNG EXP
    # attention_weights = softmax(e_values, axis=1)  # Sử dụng softmax
    
    return attention_weights

def weighted_average(embeddings, weights):
    return np.average(embeddings, axis=0, weights=weights)

# Hàm chính
def attention_based_weighted_average(embeddings):
    weights = compute_attention_weights(embeddings)
    
    print(weights)
    
    # # Có thể lấy trung bình trọng số từng hàng ở đây
    # weighted_averages = [weighted_average(embeddings, weights[i]) for i in range(weights.shape[0])]
    
    # return np.array(weighted_averages)

    # final_embedding = weighted_average(embeddings, weights.sum(axis=0) / weights.sum())
    
    # return final_embedding

    final_embedding = weighted_average(embeddings, weights.sum(axis=0))  
    
    return final_embedding

def save_embedding_vector(eb_vector, file_name):
    try:
        with open(f"my/{file_name}.txt", "w") as file:
            for dt in eb_vector:
                file.write(str(dt) + "\n")
    except Exception as e:
        print("Đã xảy ra lỗi:", e)

def main():
    for root, dirs, files in os.walk(folder_path):
        if len(files)  <= 0:
            continue
        
        parts = root.split(os.sep)  # Sử dụng os.sep để tương thích với Linux
        if len(parts) > 1:  # Đảm bảo có thư mục con
            file_name = parts[1]  # Lấy phần tử thứ hai (tương tự logic ban đầu)
        else:
            file_name = parts[0]  # Nếu không có thư mục con, lấy tên thư mục gốc
        print(file_name)
        eb_list = []
        
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):  
                file_path = os.path.join(root, file)
                
                vector_embedding = get_embedding_from_img_path(file_path)
                if vector_embedding is not None:
                    eb_list.append(vector_embedding)
                else:
                    print(f"Không thể đọc ảnh: {file_path}")
            else:
                print(f"File {file} không đúng định dạng")
        
        # weights = calculate_weights(np.array(eb_list))
        # final_embedding = weighted_average(np.array(eb_list), weights)
        # save_embedding_vector(final_embedding)

        weighted_results = attention_based_weighted_average(np.array(eb_list))
        save_embedding_vector(weighted_results, file_name)
        
if __name__ == "__main__":
    main()