class BookingManagement(BaseModule):
    
    def _initialize(self):
        self.bookings_schema = StructType([
            StructField("booking_id", StringType(), False),
            StructField("tourist_id", StringType()),
            StructField("destination_id", StringType()),
            StructField("booking_date", TimestampType()),
            StructField("travel_date", DateType()),
            StructField("duration_days", IntegerType()),
            StructField("party_size", IntegerType()),
            StructField("total_amount", DoubleType()),
            StructField("status", StringType()),
            StructField("payment_method", StringType()),
            StructField("cancellation_date", TimestampType()),
            StructField("cancellation_reason", StringType())
        ])
        self.bookings_df = self.spark.createDataFrame([], self.bookings_schema)
    
    def execute(self, params):
        action = params['action']
        
        if action == 'create':
            return self._create_booking(params)
        elif action == 'update':
            return self._update_booking(params)
        elif action == 'cancel':
            return self._cancel_booking(params)
        elif action == 'search':
            return self._search_bookings(params)
        elif action == 'analyze':
            return self._analyze_bookings(params)
        else:
            raise ValueError(f"Unknown action: {action}")
    
    def _create_booking(self, params):
        new_booking = self.spark.createDataFrame([(
            params['booking_id'],
            params['tourist_id'],
            params['destination_id'],
            datetime.datetime.now(),
            params['travel_date'],
            params['duration_days'],
            params['party_size'],
            params['total_amount'],
            'confirmed',
            params['payment_method'],
            None,
            None
        )], self.bookings_schema)
        
        self.bookings_df = self.bookings_df.union(new_booking)
        return True
    
    def _update_booking(self, params):
        booking_id = params['booking_id']
        updates = params['updates']
        
        existing = self.bookings_df.filter(col("booking_id") == booking_id)
        if existing.count() == 0:
            return False
        
        updated = existing
        if 'destination_id' in updates:
            updated = updated.withColumn("destination_id", lit(updates['destination_id']))
        if 'travel_date' in updates:
            updated = updated.withColumn("travel_date", lit(updates['travel_date']))
        if 'duration_days' in updates:
            updated = updated.withColumn("duration_days", lit(updates['duration_days']))
        if 'party_size' in updates:
            updated = updated.withColumn("party_size", lit(updates['party_size']))
        if 'total_amount' in updates:
            updated = updated.withColumn("total_amount", lit(updates['total_amount']))
        if 'payment_method' in updates:
            updated = updated.withColumn("payment_method", lit(updates['payment_method']))
        
        self.bookings_df = self.bookings_df.filter(col("booking_id") != booking_id)
        self.bookings_df = self.bookings_df.union(updated)
        return True
    
    def _cancel_booking(self, params):
        booking_id = params['booking_id']
        reason = params.get('reason', 'Not specified')
        
        existing = self.bookings_df.filter(col("booking_id") == booking_id)
        if existing.count() == 0:
            return False
        
        updated = existing.withColumn("status", lit("cancelled")) \
                         .withColumn("cancellation_date", lit(datetime.datetime.now())) \
                         .withColumn("cancellation_reason", lit(reason))
        
        self.bookings_df = self.bookings_df.filter(col("booking_id") != booking_id)
        self.bookings_df = self.bookings_df.union(updated)
        return True
    
    def _search_bookings(self, params):
        query = self.bookings_df
        
        if 'tourist_id' in params:
            query = query.filter(col("tourist_id") == params['tourist_id'])
        if 'destination_id' in params:
            query = query.filter(col("destination_id") == params['destination_id'])
        if 'status' in params:
            query = query.filter(col("status") == params['status'])
        if 'date_range' in params:
            start_date, end_date = params['date_range']
            query = query.filter(
                (col("travel_date") >= start_date) & 
                (col("travel_date") <= end_date)
            )
        
        return query.orderBy("travel_date")
    
    def _analyze_bookings(self, params):
        analysis_type = params.get('type', 'volume')
        
        if analysis_type == 'volume':
            return self.bookings_df.groupBy(
                year("travel_date").alias("year"),
                month("travel_date").alias("month")
            ).agg(
                count("*").alias("booking_count"),
                sum("total_amount").alias("total_revenue")
            ).orderBy("year", "month")
        
        elif analysis_type == 'cancellation':
            cancelled = self.bookings_df.filter(col("status") == "cancelled")
            
            return cancelled.groupBy(
                "cancellation_reason"
            ).agg(
                count("*").alias("count"),
                avg("total_amount").alias("avg_amount"),
                (count("*") / self.bookings_df.count()).alias("percentage")
            ).orderBy("count", ascending=False)
        
        elif analysis_type == 'destination_analysis':
            return self.bookings_df.groupBy("destination_id").agg(
                count("*").alias("booking_count"),
                sum("total_amount").alias("total_revenue"),
                avg("party_size").alias("avg_party_size"),
                avg("duration_days").alias("avg_duration")
            ).orderBy("total_revenue", ascending=False)
        
        else:
            raise ValueError(f"Unknown analysis type: {analysis_type}")
