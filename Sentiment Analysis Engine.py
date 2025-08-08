class SentimentAnalysisEngine(BaseModule):
    
    def _initialize(self):
        self.tokenizer = Tokenizer(inputCol="text", outputCol="words")
        self.hasher = HashingTF(inputCol="words", outputCol="raw_features", numFeatures=1000)
        self.idf = IDF(inputCol="raw_features", outputCol="features")
        self.sentiment_model = LogisticRegression(featuresCol="features", labelCol="label")
        self.pipeline = Pipeline(stages=[
            self.tokenizer,
            self.hasher,
            self.idf,
            self.sentiment_model
        ])
        
        # Load pre-trained model if available
        self.model = None
    
    def execute(self, params):
        df = params['dataframe']
        text_col = params['text_column']
        action = params.get('action', 'predict')
        
        if action == 'train':
            return self._train_model(df, text_col, params['label_column'])
        elif action == 'predict':
            return self._predict_sentiment(df, text_col)
        elif action == 'evaluate':
            return self._evaluate_model(df, text_col, params['label_column'])
        else:
            raise ValueError(f"Unknown action: {action}")
    
    def _train_model(self, df, text_col, label_col):
        self._log_execution("Training sentiment analysis model")
        
        # Prepare data
        data = df.withColumnRenamed(text_col, "text") \
                 .withColumnRenamed(label_col, "label")
        
        # Train model
        self.model = self.pipeline.fit(data)
        return self.model
    
    def _predict_sentiment(self, df, text_col):
        if not self.model:
            raise ValueError("Model not trained. Call train action first.")
        
        self._log_execution("Predicting sentiment")
        
        # Prepare data
        data = df.withColumnRenamed(text_col, "text")
        
        # Make predictions
        predictions = self.model.transform(data)
        
        # Convert raw predictions to sentiment labels
        results = predictions.withColumn(
            "sentiment",
            when(col("prediction") > 0.5, "positive").otherwise("negative")
        )
        
        return results.select("text", "sentiment", "prediction")
    
    def _evaluate_model(self, df, text_col, label_col):
        if not self.model:
            raise ValueError("Model not trained. Call train action first.")
        
        self._log_execution("Evaluating sentiment analysis model")
        
        # Prepare data
        data = df.withColumnRenamed(text_col, "text") \
                 .withColumnRenamed(label_col, "label")
        
        # Make predictions
        predictions = self.model.transform(data)
        
        # Evaluate
        evaluator = BinaryClassificationEvaluator(labelCol="label")
        auc = evaluator.evaluate(predictions)
        
        accuracy_evaluator = MulticlassClassificationEvaluator(
            labelCol="label",
            predictionCol="prediction",
            metricName="accuracy"
        )
        accuracy = accuracy_evaluator.evaluate(predictions)
        
        return {
            'auc': auc,
            'accuracy': accuracy,
            'confusion_matrix': predictions.crosstab("label", "prediction")
        }