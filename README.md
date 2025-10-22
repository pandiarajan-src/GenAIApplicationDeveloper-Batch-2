# GenAI Application Developer - Batch 2
## Machine Learning Projects Repository

This repository contains four comprehensive machine learning projects demonstrating different algorithms and use cases in business analytics, human resources, medical prediction, and real estate.

## 📋 Table of Contents
- [Project Overview](#project-overview)
- [Projects](#projects)
- [Data](#data)
- [Installation](#installation)
- [Usage](#usage)
- [Project Details](#project-details)
- [Output Files](#output-files)
- [Requirements](#requirements)

## 🎯 Project Overview

This repository showcases four machine learning applications:

1. **Sales Prediction using Multivariate Linear Regression** - Predicts product sales based on advertising budget allocation
2. **Employee Attrition Prediction using K-Nearest Neighbors** - Predicts employee turnover risk
3. **Pima Indians Diabetes Prediction using Neural Network** - Predicts diabetes outcome using a small MLP model
4. **House Price Prediction with 3D Visualization** - Predicts house prices and creates interactive 3D visualizations

Both projects include comprehensive data analysis, visualization, and model evaluation with business insights.

## 🚀 Projects

### 1. Advertising Sales Prediction (Multivariate Linear Regression)
**File:** `advertising_sales_prediction_mvlr.py`

**Purpose:** Analyzes the relationship between advertising spend across different channels (TV, Radio, Newspaper) and product sales to optimize marketing budget allocation.

**Key Features:**
- Multivariate linear regression modeling
- Comprehensive statistical analysis
- 12-panel visualization dashboard
- 3D relationship analysis
- Scenario testing and budget optimization
- ROI analysis and recommendations

### 2. Employee Attrition Prediction (K-Nearest Neighbors)
**File:** `employee_attrition_prediction_knn.py`

**Purpose:** Predicts employee attrition risk based on demographic and job-related factors to help HR departments with retention strategies.

**Key Features:**
- KNN classification with hyperparameter tuning
- Feature importance analysis
- Risk level categorization (Low/Medium/High)
- Comprehensive performance metrics
- Interactive visualizations
- Retention recommendations

### 3. Pima Indians Diabetes Prediction (Neural Network)
**File:** `pima_diabetes_neural_network.py`

**Purpose:** Builds, trains, and evaluates a small Multi-Layer Perceptron (MLP) to predict diabetes (Outcome) using the Pima Indians dataset. The script also generates visualizations for the network architecture, training history, ROC curve, and confusion matrix.

**Key Features:**
- Data validation and sanity checks for CSV input
- Neural network model construction (2 hidden layers: 12 and 8 neurons)
- Training with validation, plotting training history
- ROC curve and confusion matrix generation
- Visual network architecture drawing

### 4. House Price Prediction with 3D Visualization (Linear Regression)
**File:** `house_price_prediction_3d_plot.py`

**Purpose:** Creates a linear regression model to predict house prices based on square footage and number of bedrooms, with comprehensive 3D visualization showing the relationship between features and predicted prices.

**Key Features:**
- Linear regression modeling with two features (square feet and bedrooms)
- Interactive 3D surface plot showing prediction landscape
- Model performance evaluation (MSE, RMSE, R²)
- Multiple 2D analysis plots (actual vs predicted, residuals, feature relationships)
- Model coefficient display and interpretation

## 📊 Data

### Data Location
All datasets are stored in the `data/` directory:

```
data/
├── ad_budget_vs_sales.csv      # Advertising budget and sales data
├── employee_attrition.csv      # Employee demographics and attrition data
├── pima-indians-diabetes.csv   # (optional) Pima Indians Diabetes dataset - 8 features + target (no header)
└── home.csv                    # House price data - square feet, bedrooms, price (no header)
```

### Dataset Descriptions

#### `ad_budget_vs_sales.csv`
- **TV Budget ($)**: Television advertising spend
- **Radio Budget ($)**: Radio advertising spend  
- **Newspaper Budget ($)**: Newspaper advertising spend
- **Sales (units)**: Product sales volume

#### `employee_attrition.csv`
- **Age**: Employee age
- **JobRole**: Employee position (Sales Executive, Research Scientist, Laboratory Technician, Manager)
- **MonthlyIncome**: Monthly salary in dollars
- **JobSatisfaction**: Satisfaction level (1-4 scale)
- **YearsAtCompany**: Tenure in years
- **Attrition**: Target variable (0=No, 1=Yes)

#### `pima-indians-diabetes.csv` (expected format)
- **Pregnancies**: Number of times pregnant
- **Glucose**: Plasma glucose concentration
- **BloodPressure**: Diastolic blood pressure (mm Hg)
- **SkinThickness**: Triceps skin fold thickness (mm)
- **Insulin**: 2-Hour serum insulin (mu U/ml)
- **BMI**: Body mass index (weight in kg/(height in m)^2)
- **DiabetesPedigreeFunction**: Diabetes pedigree function
- **Age**: Age (years)
- **Outcome**: Class variable (0: No diabetes, 1: Diabetes)

#### `home.csv` (expected format)
- **Square Feet**: Total square footage of the house
- **Bedrooms**: Number of bedrooms in the house
- **Price**: House price in dollars (target variable)

## 🛠 Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Required Libraries
```bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy
```

Or install all dependencies at once:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy warnings sys
```

## 💻 Usage

### Running the Sales Prediction Model

```bash
python advertising_sales_prediction_mvlr.py data/ad_budget_vs_sales.csv
```

**Expected Output:**
- Comprehensive analysis printed to console
- `sales_prediction_analysis.png` - 12-panel analysis dashboard
- `sales_prediction_3d_analysis.png` - 3D relationship visualizations

### Running the Employee Attrition Model

```bash
python employee_attrition_prediction_knn.py data/employee_attrition.csv
```

**Expected Output:**
- Detailed classification analysis printed to console
- `employee_attrition_knn_analysis.png` - Comprehensive analysis dashboard
- `employee_attrition_feature_distributions.png` - Feature distribution analysis

### Running the Pima Diabetes Neural Network

```bash
python pima_diabetes_neural_network.py --file data/pima-indians-diabetes.csv
```

Notes on CSV input format (required):
- The script expects a CSV file with no header and exactly 9 columns: 8 feature columns followed by the target column.
- Column order (no header expected): Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome
- Outcome should be 0 or 1 (numeric).

**Expected Output:**
- Console output with dataset summary, model summary, training progress, and evaluation metrics
- `pima_diabetes_neural_network.png` - Visualization of the network architecture
- `pima_diabetes_training_history.png` - Training and validation accuracy/loss plots
- `pima_diabetes_roc_curve.png` - ROC curve and AUC
- `pima_diabetes_confusion_matrix.png` - Confusion matrix heatmap

### Running the House Price Prediction with 3D Visualization

```bash
python house_price_prediction_3d_plot.py data/home.csv
```

Notes on CSV input format (required):
- The script expects a CSV file with no header and exactly 3 columns: square_feet, bedrooms, price
- All values must be numeric
- Column order (no header expected): Square Feet, Bedrooms, Price

**Expected Output:**
- Console output with data summary, model coefficients, and performance metrics
- Interactive 3D surface plot showing the prediction landscape
- Additional 2D analysis plots (actual vs predicted, price vs features, residuals)
- Model equation displayed in the visualization

### Command Line Usage Examples

```bash
# Sales prediction analysis
python advertising_sales_prediction_mvlr.py "data/ad_budget_vs_sales.csv"

# Employee attrition prediction
python employee_attrition_prediction_knn.py "data/employee_attrition.csv"

# Pima diabetes prediction with neural network
python pima_diabetes_neural_network.py --file "data/pima-indians-diabetes.csv"

# House price prediction with 3D visualization
python house_price_prediction_3d_plot.py "data/home.csv"

# Alternative: Employee attrition script can run without specifying file path
# The script will prompt you to enter the file path
python employee_attrition_prediction_knn.py
```

## 📋 Project Details

### Sales Prediction Analysis Includes:
1. **Dataset Overview** - Basic statistics and data shape
2. **Statistical Summary** - Descriptive statistics for all features
3. **Correlation Analysis** - Feature relationships and dependencies
4. **Model Coefficients** - Linear regression parameters
5. **Performance Metrics** - R², MAE, MSE, RMSE with cross-validation
6. **Residual Analysis** - Model assumption validation
7. **Predictions vs Actual** - Model accuracy assessment
8. **Feature Importance** - Channel effectiveness ranking
9. **Scenario Testing** - Budget allocation strategies
10. **Budget Optimization** - ROI-based recommendations
11. **What-if Analysis** - Reallocation impact assessment
12. **Comprehensive Visualizations** - 12-panel dashboard + 3D plots

### Employee Attrition Analysis Includes:
1. **Dataset Overview** - Employee data summary
2. **Class Distribution** - Attrition balance analysis
3. **Statistical Summary** - Descriptive statistics
4. **Categorical Analysis** - Job role impact assessment
5. **Data Preprocessing** - Feature encoding and scaling
6. **Correlation Analysis** - Feature importance identification
7. **Train-Test Split** - Stratified data separation
8. **Hyperparameter Tuning** - Optimal K-value selection
9. **Model Training** - KNN classifier optimization
10. **Performance Metrics** - Comprehensive evaluation
11. **Confusion Matrix** - Classification accuracy breakdown
12. **Risk Analysis** - Employee risk categorization
13. **Scenario Testing** - New employee predictions
14. **Retention Recommendations** - HR strategy suggestions
15. **Visualizations** - Multi-panel analysis dashboard

## 📈 Output Files

### Generated Visualizations

#### Sales Prediction:
- `sales_prediction_analysis.png` - 12-panel comprehensive analysis including:
  - Correlation heatmap
  - Feature coefficients
  - Actual vs predicted scatter
  - Residual analysis
  - Channel-specific relationships
  - Scenario comparisons
  - ROI analysis

- `sales_prediction_3d_analysis.png` - 3D visualizations showing:
  - TV vs Radio vs Sales
  - TV vs Newspaper vs Sales  
  - Radio vs Newspaper vs Sales

#### Employee Attrition:
- `employee_attrition_knn_analysis.png` - Comprehensive dashboard including:
  - Class distribution
  - Hyperparameter tuning curves
  - Confusion matrix heatmap
  - Feature correlation analysis
  - Age vs income scatter plots
  - Risk level distributions
  - Performance metrics comparison

- `employee_attrition_feature_distributions.png` - Feature analysis including:
  - Age distributions by attrition
  - Income distributions
  - Job satisfaction patterns
  - Tenure analysis

## 📋 Requirements

### System Requirements
- **Operating System**: Windows, macOS, or Linux
- **Python Version**: 3.7+
- **Memory**: 4GB RAM minimum
- **Storage**: 100MB free space

### Python Dependencies
```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
scipy>=1.7.0
```

## 🔍 Key Insights

### Sales Prediction Model
- **Model Performance**: Typically achieves R² > 0.85
- **Key Finding**: Radio advertising shows highest ROI
- **Recommendation**: Reallocate newspaper budget to radio for optimal results

### Employee Attrition Model  
- **Model Performance**: Accuracy typically > 80%
- **Key Factors**: Job satisfaction and tenure are primary predictors
- **Risk Categories**: Employees classified into Low/Medium/High risk
- **HR Insights**: Focus on early career engagement and satisfaction improvement

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -am 'Add new feature'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Create a Pull Request

## 📝 License

This project is part of the GenAI Application Developer training program - Batch 2.

## 📞 Support

For questions or issues:
- Check the console output for detailed error messages
- Ensure all dependencies are installed correctly
- Verify CSV file paths are correct
- Review data format requirements

---
**Note**: This repository demonstrates machine learning applications for educational purposes. The models and insights should be validated with larger datasets before production use.