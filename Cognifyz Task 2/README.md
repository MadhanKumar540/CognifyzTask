# Restaurant Recommendation 

Simple Streamlit app to recommend restaurants using the provided dataset.

**Project files**
- `restaurant_recommend.py` — main Streamlit application
- `Dataset .csv` — dataset file (keep in the same folder as the script)

**Requirements**
- Python 3.8+
- Recommended packages: `streamlit`, `pandas`, `scikit-learn` (if the app trains or uses ML models)

Install dependencies (if you don't have a `requirements.txt`):
```
pip install streamlit pandas scikit-learn
```

**Run the file**
```
streamlit run restaurant_recommend.py
```

**Notes**
- Ensure the dataset file name is exactly `Dataset .csv` (including the space) or update the script to point to the correct filename/path.
- If you want, I can create a `requirements.txt` or check the script for exact dependency names.

**Case-Based Testing**

✔️ Case-Based Testing

Provide 5–10 case-based tests to validate the recommendation behavior. Example test cases:

| Test | Input Cuisine | Input Price | Input Rating | Expected Behavior |
|------|---------------:|------------:|--------------:|-------------------|
| 1    | Italian       | 2      | 3.5 | Returns mostly Italian restaurants with price >= 2 |
| 2    | Chinese       | 1      | 4.0 | High-rated Chinese restaurants (rating >= 4) |
| 3    | Indian        | 3      | 4.0 | High-price, high-rating Indian restaurants |
| 4    | Mexican       | 1      | 2.5 | Budget Mexican options with acceptable rating |
| 5    | Thai          | 2      | 4.5 | Mid-price, top-rated Thai restaurants |
| 6    | Fast Food     | 1      | 3.0 | Cheap, quick options regardless of high rating |
| 7    | French        | 4      | 4.0 | Premium French restaurants with high rating |

Use these cases to verify filtering by cuisine, price threshold, and rating threshold. Update or expand cases to match additional business rules in `restaurant_recommend.py`.

**Contact**
If you need improvements (requirements file, packaging, or a short README update), tell me what to add.
