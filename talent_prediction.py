import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

class TalentPredictor:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_names = None
    
    def load_data(self, csv_file='talent_data.csv'):
        """Load data from CSV file"""
        df = pd.read_csv(csv_file)
        print(f"📁 Data loaded: {df.shape[0]} records, {df.shape[1]} features")
        print(f"🎯 Talent distribution:\n{df['is_talented'].value_counts()}")
        return df
    
    def preprocess_data(self, df):
        """Preprocess the data"""
        # Check for missing values
        print("🔍 Checking for missing values:")
        print(df.isnull().sum())
        
        # Check class distribution
        print(f"\n📊 Class distribution:")
        print(df['is_talented'].value_counts())
        
        # Separate features and target
        X = df.drop('is_talented', axis=1)
        y = df['is_talented']
        
        self.feature_names = X.columns.tolist()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"\n📈 Training set: {X_train.shape[0]} records")
        print(f"📈 Test set: {X_test.shape[0]} records")
        print(f"📊 Training set class distribution: {y_train.value_counts().to_dict()}")
        print(f"📊 Test set class distribution: {y_test.value_counts().to_dict()}")
        
        return X_train, X_test, y_train, y_test
    
    def train_model(self, X_train, y_train):
        """Train the Random Forest model"""
        print("🤖 Training Random Forest Model...")
        
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            class_weight='balanced'  # Handle class imbalance
        )
        
        self.model.fit(X_train, y_train)
        print("✅ Model training completed!")
        
        return self.model
    
    def evaluate_model(self, X_test, y_test):
        """Evaluate model performance"""
        y_pred = self.model.predict(X_test)
        
        # FIX: Safe probability calculation
        y_pred_proba = self.model.predict_proba(X_test)
        
        # Check if we have both classes in predictions
        n_classes = y_pred_proba.shape[1]
        print(f"📊 Number of classes in predictions: {n_classes}")
        
        # If only one class, adjust probability access
        if n_classes == 1:
            # Only one class present, use that class probability
            proba_to_use = y_pred_proba[:, 0]
            print("⚠️  Only one class detected in predictions")
        else:
            # Both classes present, use probability of class 1
            proba_to_use = y_pred_proba[:, 1]
        
        # Accuracy
        accuracy = accuracy_score(y_test, y_pred)
        print(f"🎯 Model Accuracy: {accuracy:.4f}")
        
        # Classification report
        print("\n📋 Classification Report:")
        print(classification_report(y_test, y_pred))
        
        # Confusion matrix
        print("📊 Confusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        
        # Feature importance
        print("\n🔝 Feature Importance:")
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(feature_importance)
        
        return accuracy, y_pred, proba_to_use
    
    def save_model(self, filename='talent_prediction_model.pkl'):
        """Save the trained model"""
        model_data = {
            'model': self.model,
            'feature_names': self.feature_names
        }
        joblib.dump(model_data, filename)
        print(f"💾 Model saved as {filename}")
    
    def load_model(self, filename='talent_prediction_model.pkl'):
        """Load a saved model"""
        model_data = joblib.load(filename)
        self.model = model_data['model']
        self.feature_names = model_data['feature_names']
        print(f"📂 Model loaded from {filename}")
    
    def predict_new_candidate(self, candidate_data):
        """Predict talent for new candidate"""
        if self.model is None:
            raise Exception("Model not trained or loaded!")
        
        # Create DataFrame with correct feature names
        candidate_df = pd.DataFrame([candidate_data], columns=self.feature_names)
        
        prediction = self.model.predict(candidate_df)[0]
        
        # FIX: Safe probability calculation
        probabilities = self.model.predict_proba(candidate_df)
        
        if probabilities.shape[1] == 1:
            # Only one class
            probability = probabilities[0][0]
        else:
            # Both classes
            probability = probabilities[0][1] if prediction == 1 else probabilities[0][0]
        
        return prediction, probability

def check_data_balance(df):
    """Check if data is balanced"""
    talent_counts = df['is_talented'].value_counts()
    print(f"\n🔍 Data Balance Check:")
    print(f"Total records: {len(df)}")
    print(f"Class 0 (Not Talented): {talent_counts.get(0, 0)}")
    print(f"Class 1 (Talented): {talent_counts.get(1, 0)}")
    
    if len(talent_counts) == 1:
        print("❌ WARNING: Only one class present in data!")
        return False
    return True

def main():
    # Initialize predictor
    predictor = TalentPredictor()
    
    # Step 1: Load data
    df = predictor.load_data('talent_data.csv')
    
    # Check data balance
    if not check_data_balance(df):
        print("❌ Please check your data. Both classes (0 and 1) should be present.")
        return
    
    # Step 2: Preprocess data
    X_train, X_test, y_train, y_test = predictor.preprocess_data(df)
    
    # Step 3: Train model
    predictor.train_model(X_train, y_train)
    
    # Step 4: Evaluate model
    accuracy, y_pred, y_pred_proba = predictor.evaluate_model(X_test, y_test)
    
    # Step 5: Save model
    predictor.save_model()
    
    # Step 6: Test predictions
    print("\n🧪 Testing Predictions:")
    
    # Test case 1: Talented candidate
    talented_candidate = [28, 18, 4, 88, 9, 6, 8]
    pred1, prob1 = predictor.predict_new_candidate(talented_candidate)
    print(f"✅ Talented Candidate - Prediction: {pred1}, Probability: {prob1:.4f}")
    
    # Test case 2: Average candidate
    average_candidate = [32, 14, 2, 65, 6, 2, 5]
    pred2, prob2 = predictor.predict_new_candidate(average_candidate)
    print(f"❌ Average Candidate - Prediction: {pred2}, Probability: {prob2:.4f}")
    
    # Show sample of predictions
    print(f"\n📈 First 10 actual vs predicted:")
    actual_vs_predicted = pd.DataFrame({
        'Actual': y_test[:10].values,
        'Predicted': y_pred[:10]
    })
    print(actual_vs_predicted)

if __name__ == "__main__":
    main()