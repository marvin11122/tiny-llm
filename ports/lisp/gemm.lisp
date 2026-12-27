;;;; GEMM C = alpha*A*B + beta*C, matrices as sequences of row vectors (single-floats).
;; A: m x k, B: k x n, C: m x n (mutable). Zero dims allowed; mismatched dims signal an error.
(in-package :cl-user)
(defun row (m i) (elt m i)) ; works for lists and vectors-of-vectors
(defun matmul (c a b alpha beta)
  (let ((m (length a)) (k (length b)) (n (if (plusp (length b)) (length (first b)) 0)))
    (unless (or (zerop m) (zerop n)
                (and (= k (if (plusp m) (length (first a)) 0))
                     (every (lambda (r) (= (length r) k)) a)
                     (every (lambda (r) (= (length r) n)) b)
                     (= (length c) m)
                     (every (lambda (r) (= (length r) n)) c)))
      (error "GEMM dimension mismatch: m=~D k=~D n=~D" m k n))
    (loop for i below m do
      (loop for j below n do
        (let ((s 0f0))
          (loop for p below k do (incf s (* (aref (row a i) p) (aref (row b p) j))))
          (setf (aref (row c i) j) (+ (* alpha s) (* beta (aref (row c i) j)))))))
    c))
(defun make-mat (m n &optional (fill 0f0))
  (loop repeat m collect (make-array n :element-type 'single-float :initial-element fill)))
(defun test-gemm ()
  (let* ((a (list (vector 1f0 2f0) (vector 3f0 4f0)))
         (b (list (vector 5f0 6f0) (vector 7f0 8f0)))
         (c (make-mat 2 2 1f0)))
    (matmul c a b 1f0 1f0) ; A*B = [[19,22],[43,50]] + 1
    (assert (= (aref (row c 0) 0) 20f0)) (assert (= (aref (row c 0) 1) 23f0))
    (assert (= (aref (row c 1) 0) 44f0)) (assert (= (aref (row c 1) 1) 51f0))
    ;; zero-dim no-op
    (matmul (make-mat 0 3) '() (make-mat 3 3) 1f0 0f0)
    ;; mismatch signals
    (assert (handler-case (progn (matmul (make-mat 1 1) a b 1f0 0f0) nil) (error () t)))
    (format t "LISP_GEMM_OK~%")))
(test-gemm)
