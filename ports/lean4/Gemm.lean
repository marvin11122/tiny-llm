/- GEMM kernel. `dot`/`gemm` are computable over any [Zero/Add/Mul] carrier.
   Theorems proved over ℚ (exact). Float is used only in #eval (no ring laws). -/

def dot {α : Type} [Zero α] [Add α] [Mul α] : List α → List α → α
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => x * y + dot xs ys

def cols {α : Type} [Zero α] (B : List (List α)) (n : Nat) : List (List α) :=
  (List.range n).map (fun j => B.map (fun row => row.getD j 0))

/-- C = α • (A·B)  (β·C term omitted here; see Go ports for full αAB+βC). -/
def gemm {α : Type} [Zero α] [Add α] [Mul α] (a : α)
    (A B : List (List α)) (n : Nat) : List (List α) :=
  A.map (fun row => (cols B n).map (fun col => a * dot row col))

-- Exact checks over ℚ.
#eval gemm (1 : Rat) [[1,2],[3,4]] [[5,6],[7,8]] 2  -- [[19,22],[43,50]]
#eval dot [(1.0 : Float), 2.0] [3.0, 4.0]            -- 11.0

theorem dot_nil_left {α : Type} [Zero α] [Add α] [Mul α] (ys : List α) :
    dot ([] : List α) ys = 0 := rfl

theorem dot_nil_right {α : Type} [Zero α] [Add α] [Mul α] (xs : List α) :
    dot xs ([] : List α) = 0 := by
  cases xs <;> rfl

theorem dot_zero_left (ys : List Int) (n : Nat) :
    dot (List.replicate n 0) ys = 0 := by
  induction n generalizing ys with
  | zero => rfl
  | succ k ih =>
    cases ys with
    | nil => rfl
    | cons y ys => simp [dot, List.replicate_succ, ih ys]

theorem gemm_zero_alpha {A B : List (List Rat)} {n : Nat} :
    ∀ row ∈ gemm (0 : Rat) A B n, ∀ x ∈ row, x = 0 := by
  induction A with
  | nil => intro row hrow; simp [gemm] at hrow
  | cons r A ih =>
    intro row hrow x hx
    simp only [gemm, List.map_cons, List.mem_cons] at hrow
    rcases hrow with rfl | hrow
    · simp only [List.mem_map] at hx
      obtain ⟨col, _, rfl⟩ := hx
      simp
    · exact ih row hrow x hx

theorem gemm_nil {α : Type} [Zero α] [Add α] [Mul α] (a : α)
    (B : List (List α)) (n : Nat) :
    gemm a ([] : List (List α)) B n = [] := rfl
