[![Build Status](https://travis-ci.org/alex-pirozhenko/sklearn-pmml.svg)](https://travis-ci.org/alex-pirozhenko/sklearn-pmml)
[![Join the chat at https://gitter.im/alex-pirozhenko/sklearn-pmml](https://badges.gitter.im/Join%20Chat.svg)](https://gitter.im/alex-pirozhenko/sklearn-pmml?utm_source=badge&utm_medium=badge&utm_campaign=pr-badge&utm_content=badge)

# sklearn-pmml

A library that allows serialization of SciKit-Learn estimators into PMML

# Installation
The easiest way is to use pip:
```
pip install sklearn-pmml
```

# Usage

Here's a simple example of how to convert a trained scikit-learn model to PMML:

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn_pmml.convert import TransformationContext, find_converter, Schema
from sklearn_pmml.convert.features import IntegerNumericFeature, IntegerCategoricalFeature
import numpy as np

# Train a simple decision tree
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 1])
clf = DecisionTreeClassifier(max_depth=2)
clf.fit(X, y)

# Define the transformation context with input and output schemas
ctx = TransformationContext({
    Schema.INPUT: [IntegerNumericFeature('f0'), IntegerNumericFeature('f1')],
    Schema.MODEL: [IntegerNumericFeature('f0'), IntegerNumericFeature('f1')],
    Schema.DERIVED: [],
    Schema.OUTPUT: [IntegerCategoricalFeature('target', [0, 1])]
})

# Convert the model to PMML
converter = find_converter(clf)(clf, ctx)
pmml_document = converter.pmml()
print(pmml_document.toxml())
```

# Supported models
- DecisionTreeClassifier
- DecisionTreeRegressor
- GradientBoostingClassifier
- RandomForestClassifier

# PMML output

## Classification
Classifier converters can only operate with categorical outputs, and for each categorical output variable ```varname``` 
the PMML output contains the following outputs:
- categorical ```varname``` for the predicted label of the instance
- double ```varname.label``` for the probability for a given label

## Regression
Regression model PMML outputs the numeric response variable named as the output variable
