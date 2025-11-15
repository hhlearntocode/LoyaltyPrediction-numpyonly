# Bank Customer Churn Prediction

Dự đoán khả năng rời bỏ ngân hàng của khách hàng sử dụng Logistic Regression với NumPy.

## Mục lục
1. [Giới thiệu](#giới-thiệu)
2. [Dataset](#dataset)
3. [Method](#method)
4. [Installation & Setup](#installation--setup)
5. [Usage](#usage)
6. [Results](#results)
7. [Project Structure](#project-structure)
8. [Challenges & Solutions](#challenges--solutions)
9. [Future Improvements](#future-improvements)
10. [Contributors](#contributors)
11. [License](#license)

## Giới thiệu

### Mô tả bài toán
Customer churn là một thách thức quan trọng trong ngành ngân hàng. Project này xây dựng một model machine learning để dự đoán khả năng một khách hàng sẽ ngừng sử dụng dịch vụ của ngân hàng dựa trên thông tin cá nhân, hành vi giao dịch, và mức độ sử dụng tín dụng.

### Động lực và ứng dụng thực tế
- **Giảm chi phí**: Chi phí giữ chân khách hàng cũ thấp hơn rất nhiều so với thu hút khách hàng mới
- **Tối ưu marketing**: Tập trung nguồn lực vào nhóm khách hàng có nguy cơ rời đi cao
- **Cải thiện dịch vụ**: Phát hiện điểm yếu trong sản phẩm/dịch vụ qua phân tích churn patterns
- **Tăng revenue**: Giữ chân được khách hàng có giá trị cao, tăng customer lifetime value

### Mục tiêu cụ thể
- Phân tích sâu đặc điểm và hành vi của khách hàng churn vs loyal
- Xây dựng model dự đoán churn với accuracy > 85% và AUC > 0.90
- Implement Logistic Regression từ đầu sử dụng thuần numpy
- Xác định top features quan trọng nhất ảnh hưởng đến churn
- Đưa ra insights và recommendations cho business strategy

## Dataset

### Nguồn dữ liệu
Credit Card customers dataset (BankChurners.csv) chứa thông tin về khách hàng sử dụng thẻ tín dụng của một ngân hàng. Dataset bao gồm thông tin nhân khẩu học, hành vi giao dịch, và trạng thái tài khoản.

### Mô tả features
**Demographic Features:**
- **Customer_Age**: Tuổi khách hàng (18-73 tuổi)
- **Gender**: Giới tính (M/F)
- **Dependent_count**: Số người phụ thuộc (0-5)
- **Education_Level**: Trình độ học vấn (High School, Graduate, Uneducated, etc.)
- **Marital_Status**: Tình trạng hôn nhân (Married, Single, Divorced)
- **Income_Category**: Nhóm thu nhập (Less than 40K, 40K-60K, 60K-80K, etc.)

**Account Features:**
- **Card_Category**: Loại thẻ (Blue, Silver, Gold, Platinum)
- **Months_on_book**: Số tháng là khách hàng (13-56 tháng)
- **Total_Relationship_Count**: Số sản phẩm sử dụng (1-6 products)
- **Months_Inactive_12_mon**: Số tháng không hoạt động trong 12 tháng qua
- **Contacts_Count_12_mon**: Số lần ngân hàng liên hệ trong 12 tháng qua

**Transaction Features:**
- **Credit_Limit**: Hạn mức tín dụng (1438-34516)
- **Total_Revolving_Bal**: Số dư quay vòng (0-2517)
- **Total_Trans_Amt**: Tổng giá trị giao dịch trong 12 tháng (510-18484)
- **Total_Trans_Ct**: Tổng số giao dịch trong 12 tháng (10-139)
- **Avg_Utilization_Ratio**: Tỷ lệ sử dụng tín dụng (0.0-1.0)

**Target Variable:**
- **Attrition_Flag**: Existing Customer (0) hoặc Attrited Customer (1)

### Kích thước và đặc điểm
- **Tổng số samples**: 10,127 khách hàng
- **Số features**: 21 features ban đầu, 19 features sau khi loại bỏ Naive Bayes columns và CLIENTNUM
- **Target variable**: Attrition_Flag (Binary classification)
- **Class distribution**: Imbalanced dataset với ~16% Attrited (1,627 samples) và ~84% Existing (8,500 samples)
- **Missing values**: Không có missing values trong dataset
- **Data types**: Mix giữa categorical (6 features) và numerical (13 features)

## Method

### Quy trình xử lý dữ liệu
1. **Data Loading**: Parse CSV file thủ công bằng NumPy
2. **Data Cleaning**: Loại bỏ Naive Bayes columns và CLIENTNUM
3. **Feature Extraction**: Tách target variable (Attrition_Flag) khỏi features
4. **Categorical Encoding**: Label Encoding cho 6 categorical features (Gender, Education, Marital Status, Income, Card Category)
5. **Standardization**: Z-score normalization cho tất cả features (mean=0, std=1)
6. **Train-Test Split**: Chia 80% train, 20% test

### Thuật toán: Logistic Regression

Logistic Regression là thuật toán classification phù hợp cho binary prediction. Model sử dụng sigmoid function để chuyển linear combination của features thành probability (0-1), sau đó optimize bằng gradient descent để minimize binary cross-entropy loss.

**Binary Cross-Entropy Loss:**
```
L(w,b) = -1/n Σ[y_i log(ŷ_i) + (1-y_i)log(1-ŷ_i)] + λ/2n ||w||²
```

**Sigmoid Function:**
```
σ(z) = 1 / (1 + e^(-z))
```

**Gradient Descent Update:**
```
w := w - α ∂L/∂w
b := b - α ∂L/∂b
```

**L2 Regularization:**
```
∂L/∂w = 1/n X^T(ŷ - y) + λ/n w
```

### Implement với NumPy

Logistic Regression được implement hoàn toàn bằng NumPy với các kỹ thuật:

- **Matrix operations**: Sử dụng `np.einsum()` cho phép nhân ma trận hiệu quả với Einstein summation
  - Tính linear model: X @ weights cho từng sample
  - Tính gradient weights bằng matrix multiplication
  - Tính loss components bằng dot product
  
- **Vectorized sigmoid**: Áp dụng sigmoid function lên toàn bộ array một lúc

- **Gradient computation**: Tính gradient bằng matrix multiplication

- **Broadcasting**: Tự động mở rộng dimensions để tính toán hiệu quả

- **Numerical stability**: Clip values để tránh overflow/underflow trong log và exp
  - Clip input của sigmoid function để tránh exp overflow
  - Clip predictions để tránh log(0) trong loss calculation

- **L2 Regularization**: Thêm penalty term vào gradient để tránh overfitting

### Statistical Hypothesis Testing

Project sử dụng Chi-square test để kiểm định mối quan hệ giữa Education Level và Churn:

**Chi-square Test Implementation:**
- Tính contingency table từ dữ liệu
- Tính Chi-square statistic: χ² = Σ((Oᵢⱼ - Eᵢⱼ)² / Eᵢⱼ)
- Tính degrees of freedom: df = (rows - 1) × (cols - 1)
- So sánh p-value với significance level (α = 0.05)

**Hypothesis:**
- **H0**: Không có mối quan hệ giữa trình độ học vấn và churn rate
- **H1**: Có mối quan hệ giữa trình độ học vấn và churn rate

**Implementation bằng NumPy:**
- Sử dụng `np.einsum()` cho tất cả phép tính matrix/vector operations 
- Tính row sums, col sums và grand total bằng einsum
- Tính expected frequencies bằng outer product và broadcasting
- Tính Chi-square statistic bằng element-wise operations và einsum
- Xử lý edge cases: grand_total == 0, df == 0 để tránh lỗi
- P-value approximation bằng numpy

### Numerical Stability Techniques

**1. Sigmoid Function Clipping**
- Clip input của sigmoid function trước khi tính exp() để tránh:
  - Overflow: exp(700+) -> inf
  - Underflow: exp(-700+) -> 0

**2. Log Probabilities với Epsilon**
- Clip predictions về range [epsilon, 1-epsilon] trước khi tính log loss
- Đảm bảo log() không nhận giá trị 0 hoặc 1, tránh log(0) = -inf

**3. Softmax với Max Subtraction**
- Subtract max value trước exp() để giữ giá trị trong safe range
- Tránh exp overflow khi tính softmax probabilities

**4. Covariance với Centered Data**
- Center data trước khi tính covariance bằng cách subtract mean
- Giảm numerical errors từ large values trong tính toán covariance

**5. Distance Computation với Maximum Protection**
- Sử dụng maximum(0) để tránh sqrt của số âm do floating-point errors
- Đảm bảo distance values luôn non-negative

## Installation & Setup

### Requirements
- Python 3.8+
- NumPy 1.21+
- Matplotlib 3.4+
- Seaborn 0.11+
- Jupyter Notebook

### Installation Steps

1. Clone repository:
```bash
git clone <repository-url>
cd LoyaltyPrediction-numpyonly
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Launch Jupyter Notebook:
```bash
jupyter notebook
```

## Usage

### Workflow Overview
Project được tổ chức theo 3 bước tuần tự: Data Exploration -> Preprocessing -> Modeling. Chạy các notebooks theo thứ tự sau:

### 1. Data Exploration 
```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```
**Mục đích**: 
- Phân tích phân bố dữ liệu và missing values
- Visualize distribution của features cho Attrited vs Existing customers
- Tìm insights về behavioral patterns của khách hàng churn
- Trả lời 5 research questions về customer churn

**Output**: Biểu đồ phân bố, correlation matrix, insights về features quan trọng

### 2. Data Preprocessing
```bash
jupyter notebook notebooks/02_preprocessing.ipynb
```
**Mục đích**:
- Load raw data từ CSV
- Loại bỏ unnecessary columns (Naive Bayes, CLIENTNUM)
- Encode categorical features bằng Label Encoding
- Standardize numerical features (z-score normalization)
- Split train-test (80-20) với random shuffle

**Output**: Processed data files (.npy) lưu trong `data/processed/`
- X_train.npy, X_test.npy
- y_train.npy, y_test.npy
- feature_names.npy

### 3. Model Training & Evaluation
```bash
jupyter notebook notebooks/03_modeling.ipynb
```
**Mục đích**:
- Load processed data
- Train Logistic Regression với gradient descent
- Evaluate performance với accuracy, precision, recall, F1, AUC
- Visualize confusion matrix, ROC curve
- Analyze feature importance (weights)
- Đưa ra insights và recommendations

**Output**: Trained model, performance metrics, visualizations

## Results

### Model Performance Metrics

**Test Set Performance:**
- **Accuracy**: 90.61%
- **Precision**: 92.51%
- **Recall**: 96.89%
- **F1-Score**: 94.65%
- **AUC**: 0.9001

**Train Set Performance:**
- **Accuracy**: 90.44%
- **Precision**: 92.39%
- **Recall**: 96.54%
- **F1-Score**: 94.42%

**Cross-Validation (5-fold):**
- **Mean Accuracy**: 90.32% ± 0.63%

### Research Questions & Insights

Project đã trả lời 5 research questions về customer churn patterns:

#### Câu hỏi 1: Đặc điểm khách hàng rời bỏ ngân hàng
**Findings:**
- **Tuổi**: Không có sự khác biệt đáng kể giữa Attrited (46.7±7.7) và Existing (46.3±8.1)
- **Giới tính**: Nữ có churn rate cao hơn (17.4%) so với Nam (14.6%)
- **Học vấn**: Doctorate có churn rate cao nhất (21.1%), tiếp theo là Post-Graduate (17.8%)
- **Thu nhập**: Churn rate tương đối đồng đều giữa các nhóm (13.5%-17.3%)

#### Câu hỏi 2: Nhóm khách hàng có nguy cơ cao
**Findings:**
- **Transaction Count**: Khách hàng Q1 (thấp) có churn rate 37.1% so với Q4 (cao) chỉ 1.1%
- **Inactive Months**: Khách hàng inactive 3-4 tháng có churn rate cao (21.5%-29.9%)
- **Số sản phẩm**: Khách hàng chỉ dùng 1-2 sản phẩm có churn rate cao (25.6%-27.8%) so với 4-6 sản phẩm (10.5%-12.0%)
- **Loại thẻ**: Platinum card có churn rate cao nhất (25.0%) mặc dù số lượng ít (n=20)

#### Câu hỏi 3: Mối quan hệ giữa Education Level và Churn
**Hypothesis Testing**
- **H0**: Không có mối quan hệ giữa trình độ học vấn và churn rate
- **H1**: Có mối quan hệ giữa trình độ học vấn và churn rate
- **Kết quả**: Không bác bỏ H0, không có bằng chứng thống kê cho thấy sự khác biệt về tỷ lệ churn giữa hai nhóm học vấn
- **Insight**: 
  - Low Education có churn rate 15.92% (799/5019)
  - High Education có churn rate 16.21% (828/5108)
  - Mặc dù High Education có churn rate cao hơn một chút, nhưng sự khác biệt này không có ý nghĩa thống kê (p-value > 0.05)
  - Trình độ học vấn không phải là yếu tố quan trọng trong việc dự đoán churn

#### Câu hỏi 4: Vòng đời khách hàng và điểm rơi churn
**Findings:**
- Khách hàng có `Months_on_book` thấp hoặc rất cao có xu hướng churn nhiều hơn
- Điểm rơi churn xảy ra ở giai đoạn khách hàng mới và khách hàng lâu năm.

#### Câu hỏi 5: Transaction Behavior Patterns
**Findings:**
- **Total Transaction Count**: Attrited customers có transaction count thấp hơn đáng kể (Mean: ~45) so với Existing (Mean: ~65)
- **Total Transaction Amount**: Tương tự, Attrited có transaction amount thấp hơn
- **Utilization Ratio**: Attrited customers có utilization ratio thấp hơn (Mean: 0.162, Median: 0.000) so với Existing (Mean: 0.296, Median: 0.211)

### Top Features Importance

Dựa trên trọng số tuyệt đối của model Logistic Regression:

1. **Total_Trans_Ct** (2.7236) - Feature quan trọng nhất
2. **Total_Trans_Amt** (1.5876)
3. **Total_Revolving_Bal** (0.7771)
4. **Total_Relationship_Count** (0.6991)
5. **Total_Ct_Chng_Q4_Q1** (0.6763)
6. **Contacts_Count_12_mon** (0.5752)
7. **Months_Inactive_12_mon** (0.5142)
8. **Gender** (0.3459)
9. **Dependent_count** (0.1878)
10. **Marital_Status** (0.1763)

### Visualization

Tất cả biểu đồ và trực quan hóa được trình bày chi tiết trong notebooks:

- **Distribution Plots**: Phân bố tuổi, giới tính, transaction count, utilization ratio cho Attrited vs Existing customers
- **Count Plots**: So sánh churn rate theo education level, income category, card category
- **Box Plots**: So sánh utilization ratio và transaction patterns giữa 2 nhóm
- **Pie Charts**: Phân bố class imbalance (Attrited vs Existing)
- **Confusion Matrix**: Ma trận nhầm lẫn cho test set, hiển thị True Positives/Negatives và False Positives/Negatives
- **ROC Curve**: Đường cong ROC với AUC = 0.9001 cho thấy khả năng phân loại xuất sắc của model
- **Feature Importance Bar Chart**: Top 10 features quan trọng nhất dựa trên trọng số tuyệt đối

### So sánh và phân tích

Model đạt performance tốt với imbalanced data (16% Attrited, 84% Existing) nhờ:
- **L2 Regularization**: Giúp tránh overfitting và cân bằng weights
- **Gradient Descent**: Tối ưu hóa loss function hiệu quả với learning rate = 0.1 và 20,000 iterations
- **High Recall (96.89%)**: Model phát hiện được hầu hết khách hàng churn, giảm thiểu False Negatives
- **High Precision (92.51%)**: Khi model dự đoán churn, độ chính xác cao, giảm chi phí marketing không cần thiết
- **AUC = 0.9001**: Chứng tỏ model có khả năng phân biệt tốt giữa hai classes ở mọi threshold

## Project Structure

```
project/
├── README.md                
├── requirements.txt          
├── LICENSE                   
├── data/
│   ├── raw/                 
│   │   └── BankChurners.csv
│   └── processed/           
├── notebooks/
│   ├── 01_data_exploration.ipynb    
│   ├── 02_preprocessing.ipynb       
│   └── 03_modeling.ipynb            
└── src/
    ├── __init__.py
    ├── data_processing.py   
    ├── visualization.py     
    └── models.py          
```

## Challenges & Solutions

### Khó khăn với NumPy
1. **CSV parsing**: Implement manual CSV reader thay vì pandas
   - Solution: Sử dụng Python file I/O với string operations để parse từng row
   
2. **Categorical encoding**: Xây dựng label encoder từ đầu
   - Solution: np.unique() để tìm unique values, dictionary mapping cho encoding
   
3. **Train-test split**: Implement shuffle và split với np.random
   - Solution: np.random.shuffle() cho indices, fancy indexing để select samples
   
4. **Standardization**: Tính mean/std và transform manually
   - Solution: np.mean(), np.std() với axis parameter, broadcasting cho transform
   
5. **Metrics calculation**: Implement accuracy, precision, recall, F1, confusion matrix, ROC, AUC
   - Solution: Vectorized operations với boolean masking, cumulative sums cho ROC curve
   
6. **Numerical stability**: Tránh overflow/underflow trong exp() và log()
   - Solution: np.clip() để giới hạn values, thêm epsilon vào log computation
   
7. **Memory efficiency**: Xử lý large arrays hiệu quả
   - Solution: In-place operations, avoid unnecessary copies, use views thay vì copies

### Cách giải quyết chung

- **Vectorization**: Thay thế loops bằng array operations
  - ROC curve: Sử dụng `np.searchsorted()` và cumulative sums thay vì loops
  - Chi-square test: Vectorized operations cho contingency table và expected frequencies
  - Feature importance: `np.argsort()` và fancy indexing thay vì manual sorting

- **Einstein Summation**: Sử dụng `np.einsum()` cho matrix operations phức tạp
  - Matrix-vector multiplication cho linear model
  - Transpose multiplication cho gradient computation
  - Dot product cho loss calculation

- **Broadcasting**: Mở rộng dimensions tự động
  - ROC curve: Broadcasting thresholds qua tất cả samples
  - Standardization: Broadcasting mean và std across features
  - Gradient descent: Broadcasting learning rate

- **Fancy indexing**: Boolean masks, integer arrays, `np.where()` cho advanced indexing
  - Filtering data bằng boolean masks (attrited vs existing customers)
  - Quartile analysis bằng boolean masks
  - Categorical filtering bằng conditional masks

- **Memory efficiency**: 
  - Pre-allocate arrays cho weights initialization
  - Use views thay vì copies khi có thể
  - Avoid unnecessary copies: In-place operations khi có thể

## Future Improvements

1. **Handle imbalanced data**: Implement SMOTE (Synthetic Minority Over-sampling Technique) bằng NumPy
2. **Feature engineering**: Tạo interaction terms, polynomial features, binning cho numerical features
3. **Hyperparameter tuning**: Implement Grid Search và Random Search thuần NumPy
4. **Cross-validation**: K-fold cross-validation để đánh giá model stability
5. **Ensemble methods**: Voting Classifier, Bagging với multiple Logistic Regression models
6. **Other algorithms**: Decision Tree, Random Forest, Neural Network implementation với NumPy
7. **Model interpretation**: SHAP values implementation để giải thích predictions
8. **Real-time prediction**: Deploy model với Flask/FastAPI API endpoint
9. **Feature selection**: Implement Recursive Feature Elimination (RFE) bằng NumPy

## Contributors

**Sinh viên thực hiện**
- Họ tên: Nguyễn Huy Hoàng
- MSSV: 23122031
- Lớp: CSC17104 - Programming for Data Science

**Contact**
- Email: 23122031@student.hcmus.edu.vn

## License

Apache License - See LICENSE file for details


