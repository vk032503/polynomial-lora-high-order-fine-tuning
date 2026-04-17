# Polynomial LoRA: High-Order Fine-Tuning
> Learn to implement Polynomial Expansion Rank Adaptation (PolyLoRA) through hands-on PyTorch code—from mathematical foundations to production deployment

## What You'll Learn

- **Mathematical foundations** of low-rank adaptation and why linear LoRA has fundamental expressiveness limits
- **Polynomial expansion theory** and how high-order interactions capture nonlinear feature dependencies
- **Efficient tensor computation** strategies for polynomial weight updates that maintain parameter efficiency
- **Production PyTorch implementation** of PolyLoRA layers with configurable polynomial degrees
- **Benchmarking and evaluation** comparing PolyLoRA vs standard LoRA on real language modeling tasks
- **End-to-end fine-tuning pipeline** ready to plug into your existing training workflows

## Prerequisites

- **Python fundamentals**: functions, classes, type hints
- **Basic PyTorch**: tensors, nn.Module, autograd (we'll review key concepts)
- **Linear algebra basics**: matrix multiplication, rank, eigenvalues (high school level is fine)
- **Optional but helpful**: familiarity with transformer architectures and fine-tuning

## How to Use This Course

This is a **code-first course**. Every lesson is a runnable Python script with inline explanations. No slides, no videos—just working programs that demonstrate concepts.

**Learning path**: Start with `basics/01_hello_world.py` and work sequentially. Each file builds on the previous one. Run every program, read the comments, modify the code, complete the challenges.

**Time commitment**: ~4-6 hours total (30-45 min per lesson)

## Course Roadmap

| # | File | Level | Concepts | Time |
|---|------|-------|----------|------|
| 01 | `basics/01_hello_world.py` | Basics | Matrix rank, low-rank approximation, why LoRA works | ~30 min |
| 02 | `basics/02_core_concepts.py` | Basics | Standard LoRA implementation, bilinear formulation limits | ~40 min |
| 03 | `basics/03_first_real_program.py` | Basics | Simple LoRA layer in PyTorch, fine-tuning a tiny model | ~45 min |
| 04 | `intermediate/04_patterns_and_tools.py` | Intermediate | Polynomial basis functions, tensor products, Kronecker products | ~40 min |
| 05 | `intermediate/05_real_world_usage.py` | Intermediate | PolyLoRA layer implementation with degree-2 polynomials | ~50 min |
| 06 | `intermediate/06_challenge.py` | Intermediate | Configurable polynomial degrees, efficiency optimizations | ~45 min |
| 07 | `advanced/07_deep_dive.py` | Advanced | High-order tensor decompositions, memory-compute tradeoffs | ~50 min |
| 08 | `advanced/08_production_patterns.py` | Advanced | Gradient checkpointing, mixed precision, model merging | ~45 min |
| 09 | `advanced/09_capstone_project.py` | Advanced | Full fine-tuning pipeline: PolyLoRA vs LoRA benchmark | ~60 min |

## Quick Start

```bash
# Clone the repository
git clone https://github.com/vk032503/polynomial-lora-high-order-fine-tuning.git
cd polynomial-lora-high-order-fine-tuning

# Install dependencies
pip install -r requirements.txt

# Start with lesson 1
python basics/01_hello_world.py

# Run tests to verify your environment
pytest tests/test_course.py -v
```

## Repository Structure

```
polynomial-lora-high-order-fine-tuning/
├── basics/
│   ├── 01_hello_world.py          # Matrix rank and low-rank approximation
│   ├── 02_core_concepts.py        # Standard LoRA implementation
│   └── 03_first_real_program.py   # LoRA layer in PyTorch
├── intermediate/
│   ├── 04_patterns_and_tools.py   # Polynomial basis and tensor products
│   ├── 05_real_world_usage.py     # PolyLoRA layer implementation
│   └── 06_challenge.py            # Configurable polynomial degrees
├── advanced/
│   ├── 07_deep_dive.py            # High-order tensor decompositions
│   ├── 08_production_patterns.py  # Production optimizations
│   └── 09_capstone_project.py     # Full benchmark pipeline
├── tests/
│   └── test_course.py             # Automated tests
├── requirements.txt
├── .env.example
└── README.md
```

## Why This Course Exists

Low-rank adaptation (LoRA) is the de facto standard for efficient LLM fine-tuning, but its strictly linear structure fundamentally limits expressive capacity. The bilinear formulation `ΔW = BA` only captures first-order dependencies between low-rank factors.

**Polynomial Expansion Rank Adaptation (PolyLoRA)** extends LoRA with high-order polynomial interactions, enabling the modeling of nonlinear feature dependencies while maintaining parameter efficiency. This course teaches you to implement it from scratch.

## What Makes This Course Different

- **Zero fluff theory**: Every concept demonstrated through runnable code
- **Progressive complexity**: From basic matrix rank to production-ready PolyLoRA
- **Real implementations**: Not pseudocode—actual PyTorch you can use today
- **Hands-on challenges**: Each lesson ends with an exercise to cement learning
- **Production-ready**: Final capstone is a complete benchmarking pipeline

## Source / Credits

Based on the research paper:
- **Polynomial Expansion Rank Adaptation: Enhancing Low-Rank Fine-Tuning with High-Order Interactions**
- arXiv:2604.11841
- https://arxiv.org/abs/2604.11841

## Contributing

Found a bug? Have a suggestion? Open an issue or PR. This course is designed to evolve with the community.

## License

MIT License - feel free to use this code in your projects, courses, or research.

---

**Ready to go beyond linear LoRA?** Start with `basics/01_hello_world.py` and let's build something powerful. 🚀