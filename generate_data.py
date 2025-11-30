import pandas as pd
import numpy as np

def generate_talent_data(num_records=150):
    np.random.seed(42)
    
    data = {
        'age': np.random.randint(22, 40, num_records),
        'education': np.random.randint(12, 21, num_records),
        'experience': np.random.randint(1, 15, num_records),
        'skills_score': np.random.randint(60, 96, num_records),
        'interview_score': np.random.randint(5, 10, num_records),
        'previous_projects': np.random.randint(1, 10, num_records),
        'communication_skills': np.random.randint(4, 10, num_records),
    }
    
    df = pd.DataFrame(data)
    
    # IMPROVED Talent calculation logic - ensure both classes
    df['talent_score'] = (
        df['skills_score'] * 0.25 +
        df['interview_score'] * 0.25 +
        df['education'] * 0.1 +
        df['experience'] * 0.15 +
        df['previous_projects'] * 0.15 +
        df['communication_skills'] * 0.1
    )
    
    # Ensure balanced classes - use median split
    median_score = df['talent_score'].median()
    df['is_talented'] = (df['talent_score'] > median_score).astype(int)
    
    # Remove temporary column
    df = df.drop('talent_score', axis=1)
    
    # Verify both classes exist
    class_counts = df['is_talented'].value_counts()
    print(f"✅ Generated {num_records} records")
    print(f"🎯 Class distribution: {class_counts.to_dict()}")
    
    return df

# Generate and save data
talent_df = generate_talent_data(150)
talent_df.to_csv('talent_data.csv', index=False)

print("\n📊 First 5 records:")
print(talent_df.head())

print(f"\n💾 CSV file 'talent_data.csv' created successfully!")