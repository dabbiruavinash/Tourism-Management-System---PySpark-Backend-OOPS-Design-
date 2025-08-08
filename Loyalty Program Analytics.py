class LoyaltyProgramAnalytics(BaseModule):
    
    def _initialize(self):
        self.loyalty_schema = StructType([
            StructField("member_id", StringType(), False),
            StructField("tier", StringType()),
            StructField("join_date", DateType()),
            StructField("points_balance", IntegerType()),
            StructField("points_earned", IntegerType()),
            StructField("points_redeemed", IntegerType()),
            StructField("last_activity", DateType()),
            StructField("lifetime_value", DoubleType())
        ])
        self.loyalty_df = self.spark.createDataFrame([], self.loyalty_schema)
    
    def execute(self, params):
        action = params['action']
        
        if action == 'enroll':
            return self._enroll_member(params)
        elif action == 'update':
            return self._update_member(params)
        elif action == 'analyze':
            return self._analyze_program(params)
        elif action == 'predict_churn':
            return self._predict_churn(params)
        else:
            raise ValueError(f"Unknown action: {action}")
    
    def _enroll_member(self, params):
        new_member = self.spark.createDataFrame([(
            params['member_id'],
            params.get('tier', 'basic'),
            params.get('join_date', datetime.date.today()),
            params.get('points_balance', 0),
            params.get('points_earned', 0),
            params.get('points_redeemed', 0),
            params.get('last_activity', datetime.date.today()),
            params.get('lifetime_value', 0.0)
        )], self.loyalty_schema)
        
        self.loyalty_df = self.loyalty_df.union(new_member)
        return True
    
    def _update_member(self, params):
        member_id = params['member_id']
        updates = params['updates']
        
        existing = self.loyalty_df.filter(col("member_id") == member_id)
        if existing.count() == 0:
            return False
        
        updated = existing
        if 'tier' in updates:
            updated = updated.withColumn("tier", lit(updates['tier']))
        if 'points_balance' in updates:
            updated = updated.withColumn("points_balance", lit(updates['points_balance']))
        if 'points_earned' in updates:
            updated = updated.withColumn("points_earned", lit(updates['points_earned']))
        if 'points_redeemed' in updates:
            updated = updated.withColumn("points_redeemed", lit(updates['points_redeemed']))
        if 'last_activity' in updates:
            updated = updated.withColumn("last_activity", lit(updates['last_activity']))
        if 'lifetime_value' in updates:
            updated = updated.withColumn("lifetime_value", lit(updates['lifetime_value']))
        
        self.loyalty_df = self.loyalty_df.filter(col("member_id") != member_id)
        self.loyalty_df = self.loyalty_df.union(updated)
        return True
    
    def _analyze_program(self, params):
        analysis_type = params.get('type', 'engagement')
        
        if analysis_type == 'engagement':
            return self.loyalty_df.groupBy("tier").agg(
                count("*").alias("member_count"),
                avg("points_balance").alias("avg_points"),
                avg("points_earned").alias("avg_earned"),
                avg("points_redeemed").alias("avg_redeemed"),
                avg("lifetime_value").alias("avg_lifetime_value"),
                avg(datediff(lit(datetime.date.today()), col("last_activity"))).alias("avg_days_inactive")
            ).orderBy("avg_lifetime_value", ascending=False)
        
        elif analysis_type == 'cohort':
            # Analyze by join cohort
            return self.loyalty_df.groupBy(
                year("join_date").alias("join_year"),
                quarter("join_date").alias("join_quarter")
            ).agg(
                count("*").alias("member_count"),
                avg("lifetime_value").alias("avg_lifetime_value"),
                avg(datediff(lit(datetime.date.today()), col("join_date"))).alias("avg_member_duration")
            ).orderBy("join_year", "join_quarter")
        
        elif analysis_type == 'value_distribution':
            # Calculate value distribution across members
            return self.loyalty_df.select(
                "member_id",
                "tier",
                "lifetime_value",
                percent_rank().over(Window.orderBy("lifetime_value")).alias("percentile")
            ).orderBy("lifetime_value", ascending=False)
        
        else:
            raise ValueError(f"Unknown analysis type: {analysis_type}")
    
    def _predict_churn(self, params):
        # Feature engineering for churn prediction
        features = self.loyalty_df.withColumn(
            "days_since_activity",
            datediff(lit(datetime.date.today()), col("last_activity"))
        ).withColumn(
            "member_duration",
            datediff(lit(datetime.date.today()), col("join_date"))
        ).withColumn(
            "points_earn_rate",
            col("points_earned") / col("member_duration")
        ).withColumn(
            "redeem_ratio",
            col("points_redeemed") / col("points_earned")
        ).na.fill(0)
        
        # Label churned members (90+ days inactive)
        labeled = features.withColumn(
            "churned",
            (col("days_since_activity") >= 90).cast("integer")
        )
        
        # Prepare features for model
        feature_cols = [
            "tier",
            "points_balance",
            "points_earned",
            "points_redeemed",
            "days_since_activity",
            "member_duration",
            "points_earn_rate",
            "redeem_ratio",
            "lifetime_value"
        ]
        
        # Convert tier to numeric
        indexer = StringIndexer(inputCol="tier", outputCol="tier_index")
        
        # Assemble features
        assembler = VectorAssembler(
            inputCols=["tier_index"] + feature_cols[1:],
            outputCol="features"
        )
        
        # Train classifier
        lr = LogisticRegression(
            featuresCol="features",
            labelCol="churned",
            predictionCol="churn_probability"
        )
        
        pipeline = Pipeline(stages=[indexer, assembler, lr])
        model = pipeline.fit(labeled)
        
        # Make predictions
        predictions = model.transform(labeled)
        
        return {
            'model': model,
            'predictions': predictions.select(
                "member_id",
                "tier",
                "days_since_activity",
                "churned",
                "churn_probability"
            ).orderBy("churn_probability", ascending=False),
            'feature_importance': model.stages[-1].coefficients
        }
