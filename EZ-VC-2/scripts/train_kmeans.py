"""
Train multiple k-means with different number of centroids
"""
import os
default_n_threads = 1
os.environ['OPENBLAS_NUM_THREADS'] = f"{default_n_threads}"
os.environ['NUM_THREADS'] = f"{default_n_threads}"
os.environ['OMP_NUM_THREADS'] = f"{default_n_threads}"
import time
import joblib
import logging
import argparse
import numpy as np
import multiprocessing as mp
import io
from contextlib import redirect_stdout
from sklearn.cluster import MiniBatchKMeans
 
NUM_CLUSTERS = [500,1000,2000, 5000, 10000]

def setup_logger(log_file):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(log_file)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger

def train_kmeans(data_path,
                 outdir, 
                 n_clusters,
                 logger, 
                 batch_size=10000, 
                 max_iter=100, 
                 init="k-means++",
                 n_init=20, 
                 max_no_improvement=100, 
                 reassignment_ratio=0.0):
    # Loading features
    logger.info(f"Loading features from {data_path}...")
    data = np.load(data_path, mmap_mode="r")
    
    logger.info(f"Loaded features of shape: {data.shape}")

    logger.info(f"Starting training for KMeans with {n_clusters} clusters...")
    print(f"Starting training for KMeans with {n_clusters} clusters...check log file {logger.handlers[0].baseFilename}")

    kmeans = MiniBatchKMeans(n_clusters=n_clusters, 
                             batch_size=batch_size, 
                             max_iter=max_iter, 
                             n_init=n_init,
                             init=init,  
                             max_no_improvement=max_no_improvement, 
                             reassignment_ratio=reassignment_ratio, 
                             compute_labels=False, 
                             random_state=0, 
                             verbose=1)
    start_time = time.time()
    
    f = io.StringIO()
    with redirect_stdout(f):
        kmeans.fit(data)

    end_time = time.time()
    time_taken = end_time - start_time

    logger.info(f.getvalue())
    logger.info(f"Training completed for {n_clusters} clusters in {time_taken:.2f} seconds.")
    km_path = os.path.join(outdir, f"kmeans_{n_clusters}.pkl")
    joblib.dump(kmeans, km_path)
    logger.info(f"Model saved to {km_path}")

def process_kmeans(args):
    data_path, outdir, n_clusters, params, logger_file = args
    logger = setup_logger(logger_file)
    try:
        train_kmeans(data_path, outdir, n_clusters, logger, **params)
    except Exception as e:
        logger.error(f"Error while training {n_clusters} clusters: {str(e)}")

def main(args):
    os.makedirs(args.outdir, exist_ok=True)

    params = {
        "batch_size": 10000,
        "max_iter": 100,
        "init": "k-means++",
        "n_init": 20,
        "max_no_improvement": 10,
        "reassignment_ratio": 0.0,
    }
    tasks = []
    for n_clusters in NUM_CLUSTERS:
        logger_file = os.path.join(args.outdir, f"kmeans_{n_clusters}.log")
        tasks.append((args.features, args.outdir, n_clusters, params, logger_file))

    # Train KMeans models in parallel
    with mp.Pool(processes=min(len(NUM_CLUSTERS), 32)) as pool:
        pool.map(process_kmeans, tasks)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train multiple KMeans models in parallel")
    parser.add_argument("--outdir", required=True, help="Output directory to save models")
    parser.add_argument("--features", required=True, help="Path to numpy file containing features")
    args = parser.parse_args()
    main(args)








