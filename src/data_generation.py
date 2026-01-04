"""Synthetic data generation for corpus and QnA.

This module generates diverse test data including:
- Text documents (.txt)
- Markdown documents (.md)
- CSV tables
- Question-answer pairs with various types:
  - Factoid questions
  - Adversarial questions
  - Numeric questions
  - Contrastive pairs
  - Multi-hop reasoning questions
"""

import random
import json
import csv
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta

from .utils import ensure_dir, save_json


class CorpusGenerator:
    """Generate diverse synthetic documents for testing."""
    
    TOPICS = [
        "artificial intelligence", "machine learning", "climate change",
        "renewable energy", "space exploration", "quantum computing",
        "biotechnology", "cybersecurity", "blockchain", "robotics"
    ]
    
    COMPANIES = ["TechCorp", "DataSystems", "AI Solutions", "FutureTech", "InnovateCo"]
    
    def __init__(self, output_dir: str = "data/corpus"):
        """Initialize generator.
        
        Args:
            output_dir: Output directory for generated files
        """
        self.output_dir = Path(output_dir)
        ensure_dir(self.output_dir)
    
    def generate_text_documents(self, count: int = 10, topics: Optional[List[str]] = None) -> List[Path]:
        """Generate plain text documents.
        
        Args:
            count: Number of documents to generate
            topics: List of topics (uses default if None)
            
        Returns:
            List of generated file paths
        """
        if topics is None:
            topics = self.TOPICS
        
        files = []
        for i in range(count):
            topic = random.choice(topics)
            filename = f"document_{i+1:03d}_{topic.replace(' ', '_')}.txt"
            filepath = self.output_dir / filename
            
            content = self._generate_article(topic, num_paragraphs=random.randint(5, 10))
            
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            
            files.append(filepath)
        
        return files
    
    def generate_markdown_docs(self, count: int = 5, topics: Optional[List[str]] = None) -> List[Path]:
        """Generate markdown documents with structure.
        
        Args:
            count: Number of documents to generate
            topics: List of topics (uses default if None)
            
        Returns:
            List of generated file paths
        """
        if topics is None:
            topics = self.TOPICS
        
        files = []
        for i in range(count):
            topic = random.choice(topics)
            filename = f"guide_{i+1:03d}_{topic.replace(' ', '_')}.md"
            filepath = self.output_dir / filename
            
            content = self._generate_markdown_article(topic)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            
            files.append(filepath)
        
        return files
    
    def generate_csv_tables(self, count: int = 3, schemas: Optional[List[str]] = None) -> List[Path]:
        """Generate CSV tables with numeric data.
        
        Args:
            count: Number of CSV files to generate
            schemas: List of schema types (uses default if None)
            
        Returns:
            List of generated file paths
        """
        if schemas is None:
            schemas = ["sales", "employees", "products"]
        
        files = []
        for i in range(count):
            schema_type = schemas[i % len(schemas)]
            filename = f"{schema_type}_{i+1:03d}.csv"
            filepath = self.output_dir / filename
            
            if schema_type == "sales":
                self._generate_sales_csv(filepath)
            elif schema_type == "employees":
                self._generate_employees_csv(filepath)
            elif schema_type == "products":
                self._generate_products_csv(filepath)
            
            files.append(filepath)
        
        return files
    
    def _generate_article(self, topic: str, num_paragraphs: int = 5) -> str:
        """Generate a simple article about a topic."""
        title = f"{topic.title()}: An Overview\n\n"
        
        paragraphs = []
        for i in range(num_paragraphs):
            if i == 0:
                para = f"{topic.title()} is an important area of research and development. "
                para += f"It has significant implications for various industries and society as a whole. "
                para += f"Recent advances in {topic} have opened up new possibilities and applications."
            elif i == num_paragraphs - 1:
                para = f"In conclusion, {topic} continues to evolve rapidly. "
                para += f"Future developments in {topic} will likely have profound impacts. "
                para += f"Ongoing research and innovation in this field remain crucial."
            else:
                para = f"One key aspect of {topic} involves understanding its fundamental principles. "
                para += f"Researchers have made significant progress in developing {topic} technologies. "
                para += f"Applications of {topic} span across multiple domains including healthcare, finance, and education. "
                para += f"The integration of {topic} with other technologies creates new opportunities."
            
            paragraphs.append(para)
        
        return title + "\n\n".join(paragraphs)
    
    def _generate_markdown_article(self, topic: str) -> str:
        """Generate a markdown article with structure."""
        content = f"# {topic.title()}\n\n"
        content += f"## Introduction\n\n"
        content += f"{topic.title()} represents a critical area of modern technology. "
        content += f"This guide provides an overview of key concepts and applications.\n\n"
        
        content += f"## Key Concepts\n\n"
        content += f"### Definition\n\n"
        content += f"{topic.title()} can be defined as a system or approach that enables advanced capabilities. "
        content += f"It involves complex algorithms and methodologies.\n\n"
        
        content += f"### Applications\n\n"
        content += f"- Healthcare and medical diagnosis\n"
        content += f"- Financial analysis and prediction\n"
        content += f"- Manufacturing and automation\n"
        content += f"- Transportation and logistics\n\n"
        
        content += f"## Benefits and Challenges\n\n"
        content += f"The benefits of {topic} include improved efficiency, accuracy, and scalability. "
        content += f"However, challenges remain in areas such as ethics, privacy, and implementation costs.\n\n"
        
        content += f"## Future Outlook\n\n"
        content += f"The future of {topic} looks promising with ongoing research and development. "
        content += f"Emerging trends suggest wider adoption across industries.\n"
        
        return content
    
    def _generate_sales_csv(self, filepath: Path):
        """Generate sales data CSV."""
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Date', 'Product', 'Region', 'Sales', 'Units', 'Revenue'])
            
            start_date = datetime(2023, 1, 1)
            products = ['Widget A', 'Widget B', 'Gadget X', 'Gadget Y']
            regions = ['North', 'South', 'East', 'West']
            
            for i in range(100):
                date = start_date + timedelta(days=i*3)
                product = random.choice(products)
                region = random.choice(regions)
                units = random.randint(10, 500)
                price = random.uniform(50, 500)
                revenue = units * price
                
                writer.writerow([
                    date.strftime('%Y-%m-%d'),
                    product,
                    region,
                    f"${revenue:.2f}",
                    units,
                    f"${revenue:.2f}"
                ])
    
    def _generate_employees_csv(self, filepath: Path):
        """Generate employee data CSV."""
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['EmployeeID', 'Name', 'Department', 'Salary', 'HireDate', 'Performance'])
            
            departments = ['Engineering', 'Sales', 'Marketing', 'HR', 'Finance']
            first_names = ['Alice', 'Bob', 'Carol', 'David', 'Eve', 'Frank', 'Grace', 'Henry']
            last_names = ['Smith', 'Johnson', 'Williams', 'Brown', 'Jones', 'Garcia', 'Miller']
            
            for i in range(50):
                emp_id = f"EMP{i+1:04d}"
                name = f"{random.choice(first_names)} {random.choice(last_names)}"
                department = random.choice(departments)
                salary = random.randint(50000, 150000)
                hire_date = datetime(2020, 1, 1) + timedelta(days=random.randint(0, 1400))
                performance = random.uniform(3.0, 5.0)
                
                writer.writerow([
                    emp_id,
                    name,
                    department,
                    f"${salary}",
                    hire_date.strftime('%Y-%m-%d'),
                    f"{performance:.1f}"
                ])
    
    def _generate_products_csv(self, filepath: Path):
        """Generate product catalog CSV."""
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['ProductID', 'Name', 'Category', 'Price', 'Stock', 'Rating'])
            
            categories = ['Electronics', 'Furniture', 'Clothing', 'Books', 'Sports']
            
            for i in range(80):
                prod_id = f"PROD{i+1:04d}"
                name = f"Product {i+1}"
                category = random.choice(categories)
                price = random.uniform(10, 1000)
                stock = random.randint(0, 500)
                rating = random.uniform(3.0, 5.0)
                
                writer.writerow([
                    prod_id,
                    name,
                    category,
                    f"${price:.2f}",
                    stock,
                    f"{rating:.1f}"
                ])


class QnAGenerator:
    """Generate question-answer pairs with metadata."""
    
    def __init__(self, corpus_dir: str = "data/corpus"):
        """Initialize generator.
        
        Args:
            corpus_dir: Directory containing corpus files
        """
        self.corpus_dir = Path(corpus_dir)
    
    def generate_factoid_questions(self, count: int = 20) -> List[Dict]:
        """Generate simple factoid questions.
        
        Args:
            count: Number of questions to generate
            
        Returns:
            List of question dictionaries
        """
        templates = [
            "What is {topic}?",
            "When was {topic} developed?",
            "Who invented {topic}?",
            "Where is {topic} used?",
            "What are the applications of {topic}?",
            "How does {topic} work?",
        ]
        
        topics = CorpusGenerator.TOPICS
        questions = []
        
        for i in range(count):
            topic = random.choice(topics)
            template = random.choice(templates)
            question = template.format(topic=topic)
            
            # Generate simple answer
            answer = f"{topic.title()} is an important field with various applications."
            
            questions.append({
                "question_id": f"factoid_{i+1:03d}",
                "question": question,
                "answer": answer,
                "type": "factoid",
                "citations": [],
                "metadata": {"topic": topic}
            })
        
        return questions
    
    def generate_adversarial_questions(self, count: int = 10) -> List[Dict]:
        """Generate adversarial/contrastive questions.
        
        Args:
            count: Number of questions to generate
            
        Returns:
            List of question dictionaries
        """
        questions = []
        
        adversarial_templates = [
            ("What is the opposite of {topic}?", "The opposite of {topic} is not well-defined."),
            ("Is {topic} better than {other_topic}?", "Comparing {topic} and {other_topic} depends on context."),
            ("Why is {topic} controversial?", "{topic} may have ethical and practical considerations."),
        ]
        
        topics = CorpusGenerator.TOPICS
        
        for i in range(count):
            topic = random.choice(topics)
            other_topic = random.choice([t for t in topics if t != topic])
            template, answer_template = random.choice(adversarial_templates)
            
            question = template.format(topic=topic, other_topic=other_topic)
            answer = answer_template.format(topic=topic, other_topic=other_topic)
            
            questions.append({
                "question_id": f"adversarial_{i+1:03d}",
                "question": question,
                "answer": answer,
                "type": "adversarial",
                "citations": [],
                "metadata": {"topic": topic, "adversarial": True}
            })
        
        return questions
    
    def generate_numeric_questions(self, csv_files: List[Path], count: int = 15) -> List[Dict]:
        """Generate numeric questions about CSV data.
        
        Args:
            csv_files: List of CSV file paths
            count: Number of questions to generate
            
        Returns:
            List of question dictionaries
        """
        if not csv_files:
            return []
        
        questions = []
        numeric_templates = [
            ("What is the total {column}?", "sum"),
            ("What is the average {column}?", "average"),
            ("What is the maximum {column}?", "max"),
            ("What is the minimum {column}?", "min"),
            ("How many entries are in the {file}?", "count"),
        ]
        
        for i in range(count):
            csv_file = random.choice(csv_files)
            template, operation = random.choice(numeric_templates)
            
            # Extract likely numeric column from filename
            if "sales" in csv_file.name.lower():
                column = random.choice(["revenue", "units", "sales"])
            elif "employee" in csv_file.name.lower():
                column = random.choice(["salary", "performance"])
            else:
                column = "value"
            
            question = template.format(column=column, file=csv_file.stem)
            answer = f"The {operation} of {column} needs to be calculated from the data."
            
            questions.append({
                "question_id": f"numeric_{i+1:03d}",
                "question": question,
                "answer": answer,
                "type": "numeric",
                "citations": [str(csv_file)],
                "metadata": {
                    "csv_file": str(csv_file),
                    "operation": operation,
                    "column": column
                }
            })
        
        return questions
    
    def generate_contrastive_pairs(self, count: int = 10) -> List[Dict]:
        """Generate contrastive question pairs.
        
        Args:
            count: Number of pairs to generate
            
        Returns:
            List of question dictionaries
        """
        questions = []
        topics = CorpusGenerator.TOPICS
        
        for i in range(count):
            topic1 = random.choice(topics)
            topic2 = random.choice([t for t in topics if t != topic1])
            
            # Positive example
            questions.append({
                "question_id": f"contrastive_{i+1:03d}_positive",
                "question": f"What are the benefits of {topic1}?",
                "answer": f"{topic1.title()} offers many benefits including improved efficiency.",
                "type": "contrastive",
                "citations": [],
                "metadata": {
                    "topic": topic1,
                    "contrastive_pair": f"contrastive_{i+1:03d}_negative",
                    "label": "positive"
                }
            })
            
            # Negative example
            questions.append({
                "question_id": f"contrastive_{i+1:03d}_negative",
                "question": f"What are the drawbacks of {topic2}?",
                "answer": f"{topic2.title()} has some challenges that need to be addressed.",
                "type": "contrastive",
                "citations": [],
                "metadata": {
                    "topic": topic2,
                    "contrastive_pair": f"contrastive_{i+1:03d}_positive",
                    "label": "negative"
                }
            })
        
        return questions
    
    def save_qna_json(self, questions: List[Dict], output_path: Path) -> None:
        """Save questions to JSON file.
        
        Args:
            questions: List of question dictionaries
            output_path: Output file path
        """
        ensure_dir(output_path.parent)
        save_json(questions, output_path)
    
    def generate_full_dataset(
        self,
        output_dir: str = "data/qna",
        num_factoid: int = 30,
        num_adversarial: int = 15,
        num_numeric: int = 20,
        num_contrastive: int = 10
    ) -> Dict[str, Path]:
        """Generate a complete QnA dataset.
        
        Args:
            output_dir: Output directory
            num_factoid: Number of factoid questions
            num_adversarial: Number of adversarial questions
            num_numeric: Number of numeric questions
            num_contrastive: Number of contrastive pairs
            
        Returns:
            Dictionary mapping split names to file paths
        """
        output_dir = Path(output_dir)
        ensure_dir(output_dir)
        
        # Generate all questions
        all_questions = []
        all_questions.extend(self.generate_factoid_questions(num_factoid))
        all_questions.extend(self.generate_adversarial_questions(num_adversarial))
        
        # Generate numeric questions if CSV files exist
        csv_files = list(self.corpus_dir.glob("*.csv"))
        if csv_files:
            all_questions.extend(self.generate_numeric_questions(csv_files, num_numeric))
        
        all_questions.extend(self.generate_contrastive_pairs(num_contrastive))
        
        # Shuffle and split
        random.shuffle(all_questions)
        split_idx = int(len(all_questions) * 0.8)
        
        train_questions = all_questions[:split_idx]
        dev_questions = all_questions[split_idx:]
        
        # Save splits
        train_path = output_dir / "train.json"
        dev_path = output_dir / "dev.json"
        
        self.save_qna_json(train_questions, train_path)
        self.save_qna_json(dev_questions, dev_path)
        
        return {"train": train_path, "dev": dev_path}


def main():
    """Generate synthetic corpus and QnA data."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate synthetic corpus and QnA data")
    parser.add_argument('--corpus-dir', default='data/corpus', help='Output directory for corpus')
    parser.add_argument('--qna-dir', default='data/qna', help='Output directory for QnA')
    parser.add_argument('--num-txt', type=int, default=10, help='Number of text files')
    parser.add_argument('--num-md', type=int, default=5, help='Number of markdown files')
    parser.add_argument('--num-csv', type=int, default=3, help='Number of CSV files')
    parser.add_argument('--num-questions', type=int, default=100, help='Total number of questions')
    
    args = parser.parse_args()
    
    print("Generating synthetic corpus...")
    corpus_gen = CorpusGenerator(args.corpus_dir)
    
    txt_files = corpus_gen.generate_text_documents(args.num_txt)
    print(f"Generated {len(txt_files)} text documents")
    
    md_files = corpus_gen.generate_markdown_docs(args.num_md)
    print(f"Generated {len(md_files)} markdown documents")
    
    csv_files = corpus_gen.generate_csv_tables(args.num_csv)
    print(f"Generated {len(csv_files)} CSV files")
    
    print("\nGenerating QnA dataset...")
    qna_gen = QnAGenerator(args.corpus_dir)
    
    splits = qna_gen.generate_full_dataset(
        output_dir=args.qna_dir,
        num_factoid=int(args.num_questions * 0.4),
        num_adversarial=int(args.num_questions * 0.2),
        num_numeric=int(args.num_questions * 0.25),
        num_contrastive=int(args.num_questions * 0.15)
    )
    
    print(f"Generated train set: {splits['train']}")
    print(f"Generated dev set: {splits['dev']}")
    print("\nData generation complete!")


if __name__ == "__main__":
    main()

