package com.njit.cs643;

import org.apache.spark.SparkConf;
import org.apache.spark.ml.PipelineModel;
import org.apache.spark.ml.evaluation.RegressionEvaluator;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;

import java.io.File;

public class PredictEnergy {

    public static void main(String[] args) {
        if (args.length < 1) {
            System.err.println("Usage: PredictEnergy <testFilePath> [savedModelPath]");
            System.exit(1);
        }

        String testFilePath = resolveTestFilePath(args[0]);
        String modelPath = resolveModelPath(args);

        SparkConf conf = new SparkConf()
                .setAppName("CS643-SingleNode-Energy-Prediction")
                .set("spark.ui.enabled", "false");
        if (!conf.contains("spark.master")) {
            conf.setMaster("local[*]");
        }

        SparkSession spark = SparkSession.builder().config(conf).getOrCreate();
        spark.sparkContext().setLogLevel("ERROR");

        System.out.println("==================================================================");
        System.out.println("CS 643 Energy Consumption Prediction Application");
        System.out.println("Model Directory : " + modelPath);
        System.out.println("Test Dataset    : " + testFilePath);
        System.out.println("==================================================================");

        PipelineModel model = PipelineModel.load(modelPath);
        Dataset<Row> testDf = DataUtils.loadDataset(spark, testFilePath);
        Dataset<Row> predictions = model.transform(testDf);

        RegressionEvaluator rmseEvaluator = new RegressionEvaluator()
                .setLabelCol(DataUtils.LABEL_COL)
                .setPredictionCol("prediction")
                .setMetricName("rmse");

        RegressionEvaluator r2Evaluator = new RegressionEvaluator()
                .setLabelCol(DataUtils.LABEL_COL)
                .setPredictionCol("prediction")
                .setMetricName("r2");

        double rmse = rmseEvaluator.evaluate(predictions);
        double r2 = r2Evaluator.evaluate(predictions);

        System.out.println("\nSample Predictions (Top 10 Rows):");
        predictions.select(
                "Building Type",
                "Square Footage",
                "Number of Occupants",
                "Appliances Used",
                "Average Temperature",
                "Day of Week",
                DataUtils.LABEL_COL,
                "prediction"
        ).show(10, false);

        System.out.println("==================================================================");
        System.out.printf("Total Test Records Evaluated     : %d%n", testDf.count());
        System.out.printf("R-Squared (R2)                   : %.6f%n", r2);
        System.out.printf("Root Mean Squared Error (RMSE)   : %.6f%n", rmse);
        System.out.println("==================================================================");

        spark.stop();
    }

    private static String resolveTestFilePath(String rawPath) {
        if (rawPath.startsWith("s3://") || rawPath.startsWith("s3a://") || rawPath.startsWith("hdfs://")) {
            return rawPath;
        }
        File direct = new File(rawPath);
        if (direct.exists()) {
            return direct.getAbsolutePath();
        }
        // Fallback if container user passed bare filename while mounting host dir to /data
        File mounted = new File("/data", direct.getName());
        if (mounted.exists()) {
            return mounted.getAbsolutePath();
        }
        System.err.println("ERROR: Test dataset file not found at '" + rawPath + "'");
        System.exit(1);
        return rawPath;
    }

    private static String resolveModelPath(String[] args) {
        if (args.length >= 2 && !args[1].isBlank()) {
            return args[1];
        }
        String envPath = System.getenv("MODEL_PATH");
        if (envPath != null && !envPath.isBlank() && new File(envPath).exists()) {
            return envPath;
        }
        if (new File("/app/saved-model").exists()) {
            return "/app/saved-model";
        }
        return "saved-model";
    }
}