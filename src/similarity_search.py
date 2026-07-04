import numpy as np
import faiss
import time
import pandas as pd

def cosine_similarity_brute_force(query_vector, database_vectors, k=5):
    """
    Manually calculates cosine similarity between a query vector and a database of vectors.
    Returns the indices of the top-k nearest neighbors and their similarities.
    
    Formula: CosineSim(A, B) = (A . B) / (||A|| * ||B||)
    """
    # Reshape query to 2D if it's 1D
    if len(query_vector.shape) == 1:
        query_vector = query_vector.reshape(1, -1)
        
    # Calculate norms
    query_norm = np.linalg.norm(query_vector, axis=1, keepdims=True)
    db_norms = np.linalg.norm(database_vectors, axis=1, keepdims=True).T
    
    # Calculate dot product
    dot_product = np.dot(query_vector, database_vectors.T)
    
    # Avoid division by zero
    norms_product = np.dot(query_norm, db_norms)
    norms_product[norms_product == 0] = 1e-10
    
    # Cosine similarities
    similarities = dot_product / norms_product
    
    # Get top-k indices (sorted descending)
    flat_similarities = similarities[0]
    top_k_indices = np.argsort(flat_similarities)[::-1][:k]
    top_k_similarities = flat_similarities[top_k_indices]
    
    return top_k_indices, top_k_similarities

def faiss_cosine_search(query_vector, database_vectors, k=5):
    """
    Uses FAISS to search for the nearest neighbors using Inner Product on L2-normalized vectors
    (which is mathematically equivalent to cosine similarity).
    """
    # Ensure vectors are float32 (FAISS requirement)
    db_float = database_vectors.astype('float32')
    q_float = query_vector.astype('float32')
    
    if len(q_float.shape) == 1:
        q_float = q_float.reshape(1, -1)
        
    dimension = db_float.shape[1]
    
    # Normalize database and query vectors to unit length for cosine similarity
    faiss.normalize_L2(db_float)
    faiss.normalize_L2(q_float)
    
    # Create IndexFlatIP (Inner Product)
    index = faiss.IndexFlatIP(dimension)
    index.add(db_float)
    
    # Search index
    similarities, indices = index.search(q_float, k)
    
    return indices[0], similarities[0]

def run_scaling_benchmark(dimensions=[57, 384], database_sizes=[100, 1000, 10000, 50000], num_queries=50, k=5):
    """
    Benchmarks NumPy brute-force vs FAISS-CPU across various dataset sizes and feature dimensions.
    Returns a pandas DataFrame with results.
    """
    results = []
    
    print("\n=== Running Similarity Search Scaling Benchmark ===")
    for dim in dimensions:
        dim_name = "Audio (57d)" if dim == 57 else "Metadata (384d)"
        print(f"\nEvaluating {dim_name} space...")
        
        for size in database_sizes:
            # Generate random synthetic data to scale up precisely
            np.random.seed(42)
            db = np.random.randn(size, dim).astype('float32')
            queries = np.random.randn(num_queries, dim).astype('float32')
            
            # --- NumPy Brute Force Benchmark ---
            start_time = time.time()
            for i in range(num_queries):
                _ = cosine_similarity_brute_force(queries[i], db, k=k)
            numpy_duration = (time.time() - start_time) / num_queries * 1000 # ms per query
            
            # --- FAISS Benchmark ---
            # Time the index build
            build_start = time.time()
            db_norm = db.copy()
            faiss.normalize_L2(db_norm)
            index = faiss.IndexFlatIP(dim)
            index.add(db_norm)
            build_duration = (time.time() - build_start) * 1000 # total build time in ms
            
            # Time the search
            queries_norm = queries.copy()
            faiss.normalize_L2(queries_norm)
            search_start = time.time()
            for i in range(num_queries):
                _, _ = index.search(queries_norm[i:i+1], k)
            faiss_search_duration = (time.time() - search_start) / num_queries * 1000 # ms per query
            
            speedup = numpy_duration / faiss_search_duration if faiss_search_duration > 0 else float('inf')
            
            results.append({
                'Dimension': dim_name,
                'Dataset Size': size,
                'NumPy Brute Force (ms)': numpy_duration,
                'FAISS Index Build (ms)': build_duration,
                'FAISS Search (ms)': faiss_search_duration,
                'Speedup (x)': speedup
            })
            print(f"Size: {size:6d} | NumPy: {numpy_duration:7.3f} ms/query | FAISS Search: {faiss_search_duration:7.3f} ms/query | Speedup: {speedup:6.1f}x")
            
    return pd.DataFrame(results)

if __name__ == '__main__':
    # Test parity on a small sample
    np.random.seed(42)
    db = np.random.randn(10, 5).astype('float32')
    q = np.random.randn(5).astype('float32')
    
    np_idx, np_sims = cosine_similarity_brute_force(q, db, k=3)
    faiss_idx, faiss_sims = faiss_cosine_search(q, db, k=3)
    
    print("NumPy Results:")
    print("Indices:", np_idx)
    print("Similarities:", np_sims)
    
    print("\nFAISS Results:")
    print("Indices:", faiss_idx)
    print("Similarities:", faiss_sims)
    
    # Assert they match
    assert np.allclose(np_idx, faiss_idx), "Index mismatch!"
    assert np.allclose(np_sims, faiss_sims, atol=1e-5), "Similarity value mismatch!"
    print("\nParity test passed! Both methods return identical search results.")
    
    # Run a quick benchmark
    df_bench = run_scaling_benchmark(database_sizes=[100, 1000, 5000])
