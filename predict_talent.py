import joblib
import pandas as pd

def predict_single_candidate():
    """Predict talent for a single candidate"""
    
    # Load model
    try:
        model_data = joblib.load('talent_prediction_model.pkl')
        model = model_data['model']
        feature_names = model_data['feature_names']
        print("✅ Model loaded successfully!")
    except:
        print("❌ Model not found! Please train the model first.")
        return
    
    # Get input from user
    print("\n🎯 Enter candidate details:")
    age = int(input("Age (22-40): "))
    education = int(input("Education Years (12-20): "))
    experience = int(input("Experience Years (1-15): "))
    skills_score = int(input("Skills Score (60-95): "))
    interview_score = int(input("Interview Score (5-9): "))
    previous_projects = int(input("Previous Projects (1-9): "))
    communication_skills = int(input("Communication Skills (4-9): "))
    
    # Create candidate data
    candidate_data = [age, education, experience, skills_score, 
                     interview_score, previous_projects, communication_skills]
    
    # Make prediction
    candidate_df = pd.DataFrame([candidate_data], columns=feature_names)
    prediction = model.predict(candidate_df)[0]
    
    # FIX: Safe probability calculation
    probabilities = model.predict_proba(candidate_df)
    
    if probabilities.shape[1] == 1:
        probability = probabilities[0][0]
    else:
        probability = probabilities[0][1] if prediction == 1 else probabilities[0][0]
    
    # Display result
    print(f"\n{'='*50}")
    if prediction == 1:
        print(f"🎉 RESULT: TALENTED CANDIDATE!")
    else:
        print(f"❌ RESULT: NOT TALENTED")
    print(f"📊 Confidence: {probability:.2%}")
    print(f"🔢 Probability Score: {probability:.4f}")
    print(f"{'='*50}")

if __name__ == "__main__":
    predict_single_candidate()