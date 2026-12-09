package com.njit.cs643;

import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.functions;
import org.apache.spark.sql.types.DataTypes;

public final class DataUtils {

    public static final String LABEL_COL = "Energy Consumption";

    private DataUtils() {
    }

    public static Dataset<Row> loadDataset(SparkSession spark, String path) {
        Dataset<Row> raw = spark.read()
                .option("header", "true")
                .option("inferSchema", "false")
                .option("ignoreLeadingWhiteSpace", "true")
                .option("ignoreTrailingWhiteSpace", "true")
                .csv(path);

        // Trim column names in case TestDataset.csv contains trailing header spaces
        for (String colName : raw.columns()) {
            String clean = colName.trim();
            if (!colName.equals(clean)) {
                raw = raw.withColumnRenamed(colName, clean);
            }
        }

        return raw
                .withColumn("Building Type", functions.trim(functions.col("Building Type")))
                .withColumn("Day of Week", functions.trim(functions.col("Day of Week")))
                .withColumn("Square Footage", functions.col("Square Footage").cast(DataTypes.DoubleType))
                .withColumn("Number of Occupants", functions.col("Number of Occupants").cast(DataTypes.DoubleType))
                .withColumn("Appliances Used", functions.col("Appliances Used").cast(DataTypes.DoubleType))
                .withColumn("Average Temperature", functions.col("Average Temperature").cast(DataTypes.DoubleType))
                .withColumn(LABEL_COL, functions.col(LABEL_COL).cast(DataTypes.DoubleType))
                .na().drop();
    }
}