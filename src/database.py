"""
Database management module using SQLAlchemy and SQLite.
Defines schemas for products, reviews, aspect predictions, datasets, training runs, and history.
"""

from datetime import datetime
from typing import List, Dict, Any, Optional
import json

from sqlalchemy import (
    create_engine, Column, Integer, String, Float, Text,
    DateTime, ForeignKey, Boolean
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship, scoped_session
import config

Base = declarative_base()


class Product(Base):
    __tablename__ = "products"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(255), unique=True, nullable=False, index=True)
    category = Column(String(100), default="General E-Commerce")
    description = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    reviews = relationship("Review", back_populates="product", cascade="all, delete-orphan")
    history_records = relationship("AnalysisHistory", back_populates="product", cascade="all, delete-orphan")


class Review(Base):
    __tablename__ = "reviews"

    id = Column(Integer, primary_key=True, autoincrement=True)
    product_id = Column(Integer, ForeignKey("products.id"), nullable=False, index=True)
    review_text = Column(Text, nullable=False)
    rating = Column(Float, nullable=True)
    source = Column(String(100), default="manual")
    return_status = Column(String(50), default="Not Returned")  # Returned, Exchange/Replacement, Kept, Not Returned
    return_reason = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    product = relationship("Product", back_populates="reviews")
    predictions = relationship("AspectPrediction", back_populates="review", cascade="all, delete-orphan")


class AspectPrediction(Base):
    __tablename__ = "aspect_predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    review_id = Column(Integer, ForeignKey("reviews.id"), nullable=False, index=True)
    aspect_term = Column(String(150), nullable=False, index=True)
    aspect_category = Column(String(100), nullable=False, index=True)
    sentiment = Column(String(50), nullable=False)  # positive, negative, neutral
    confidence = Column(Float, default=1.0)
    supporting_sentence = Column(Text, nullable=True)
    start_char = Column(Integer, nullable=True)
    end_char = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    review = relationship("Review", back_populates="predictions")


class DatasetMetadata(Base):
    __tablename__ = "dataset_metadata"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(200), nullable=False)
    record_count = Column(Integer, default=0)
    source_type = Column(String(50), default="xml")  # xml, csv, json, jsonl
    filepath = Column(String(500), nullable=False)
    description = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class TrainingRun(Base):
    __tablename__ = "training_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_type = Column(String(100), nullable=False)  # aspect_extractor, sentiment_classifier
    architecture = Column(String(100), nullable=False)  # baseline, transformer
    epochs = Column(Integer, default=1)
    batch_size = Column(Integer, default=16)
    learning_rate = Column(Float, default=0.001)
    metrics_json = Column(Text, nullable=True)
    status = Column(String(50), default="COMPLETED")  # COMPLETED, FAILED, RUNNING
    created_at = Column(DateTime, default=datetime.utcnow)


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String(150), nullable=False)
    version = Column(String(50), nullable=False)
    model_path = Column(String(500), nullable=False)
    is_active = Column(Boolean, default=True)
    metrics_summary = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class AnalysisHistory(Base):
    __tablename__ = "analysis_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    product_id = Column(Integer, ForeignKey("products.id"), nullable=True)
    product_name = Column(String(255), nullable=False)
    review_count = Column(Integer, default=0)
    aspects_count = Column(Integer, default=0)
    positive_count = Column(Integer, default=0)
    negative_count = Column(Integer, default=0)
    neutral_count = Column(Integer, default=0)
    returned_count = Column(Integer, default=0)
    return_rate = Column(Float, default=0.0)
    summary_text = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    product = relationship("Product", back_populates="history_records")


# Engine and Session initialization
engine = create_engine(config.DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = scoped_session(sessionmaker(autocommit=False, autoflush=False, bind=engine))


def init_db():
    """Create all database tables and perform migrations for schema updates if needed."""
    Base.metadata.create_all(bind=engine)

    # Safe SQLite column migration
    with engine.connect() as conn:
        try:
            # Check reviews table
            r_cols = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(reviews)").fetchall()]
            if "return_status" not in r_cols:
                conn.exec_driver_sql("ALTER TABLE reviews ADD COLUMN return_status VARCHAR(50) DEFAULT 'Not Returned'")
            if "return_reason" not in r_cols:
                conn.exec_driver_sql("ALTER TABLE reviews ADD COLUMN return_reason VARCHAR(255)")

            # Check analysis_history table
            h_cols = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(analysis_history)").fetchall()]
            if "returned_count" not in h_cols:
                conn.exec_driver_sql("ALTER TABLE analysis_history ADD COLUMN returned_count INTEGER DEFAULT 0")
            if "return_rate" not in h_cols:
                conn.exec_driver_sql("ALTER TABLE analysis_history ADD COLUMN return_rate FLOAT DEFAULT 0.0")
            conn.commit()
        except Exception:
            pass


def get_db():
    """Get a database session context."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# Database Helper Operations
def get_or_create_product(name: str, category: str = "General E-Commerce", description: str = "") -> Product:
    session = SessionLocal()
    try:
        name = name.strip()
        product = session.query(Product).filter(Product.name == name).first()
        if not product:
            product = Product(name=name, category=category, description=description)
            session.add(product)
            session.commit()
            session.refresh(product)
        return product
    finally:
        session.close()


def get_all_products() -> List[Dict[str, Any]]:
    session = SessionLocal()
    try:
        products = session.query(Product).order_by(Product.name).all()
        return [
            {"id": p.id, "name": p.name, "category": p.category, "description": p.description, "created_at": p.created_at}
            for p in products
        ]
    finally:
        session.close()


def save_analysis_session(
    product_name: str,
    reviews_data: List[Dict[str, Any]],
    summary_text: str = ""
) -> int:
    """
    Saves product, reviews, predictions, and an analysis history summary record.
    Returns the history record ID.
    """
    session = SessionLocal()
    try:
        product = session.query(Product).filter(Product.name == product_name).first()
        if not product:
            product = Product(name=product_name, category="General E-Commerce")
            session.add(product)
            session.flush()

        pos_count = 0
        neg_count = 0
        neu_count = 0
        returned_count = 0
        total_aspects = 0

        for r_item in reviews_data:
            r_status = r_item.get("return_status", "Not Returned")
            r_reason = r_item.get("return_reason")
            if r_status in ("Returned", "Exchange/Replacement"):
                returned_count += 1

            review = Review(
                product_id=product.id,
                review_text=r_item["text"],
                rating=r_item.get("rating"),
                source=r_item.get("source", "manual"),
                return_status=r_status,
                return_reason=r_reason
            )
            session.add(review)
            session.flush()

            for aspect in r_item.get("aspects", []):
                total_aspects += 1
                sentiment = aspect.get("sentiment", "neutral").lower()
                if sentiment == "positive":
                    pos_count += 1
                elif sentiment == "negative":
                    neg_count += 1
                else:
                    neu_count += 1

                pred = AspectPrediction(
                    review_id=review.id,
                    aspect_term=aspect.get("term", "").strip(),
                    aspect_category=aspect.get("category", "General"),
                    sentiment=sentiment,
                    confidence=aspect.get("confidence", 1.0),
                    supporting_sentence=aspect.get("sentence", r_item["text"]),
                    start_char=aspect.get("start_char"),
                    end_char=aspect.get("end_char")
                )
                session.add(pred)

        total_rev = len(reviews_data)
        ret_rate = round((returned_count / max(1, total_rev)) * 100, 1)

        history = AnalysisHistory(
            product_id=product.id,
            product_name=product.name,
            review_count=total_rev,
            aspects_count=total_aspects,
            positive_count=pos_count,
            negative_count=neg_count,
            neutral_count=neu_count,
            returned_count=returned_count,
            return_rate=ret_rate,
            summary_text=summary_text
        )
        session.add(history)
        session.commit()
        return history.id
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_all_history() -> List[Dict[str, Any]]:
    session = SessionLocal()
    try:
        records = session.query(AnalysisHistory).order_by(AnalysisHistory.created_at.desc()).all()
        return [
            {
                "id": r.id,
                "product_id": r.product_id,
                "product_name": r.product_name,
                "review_count": r.review_count,
                "aspects_count": r.aspects_count,
                "positive_count": r.positive_count,
                "negative_count": r.negative_count,
                "neutral_count": r.neutral_count,
                "returned_count": getattr(r, "returned_count", 0) or 0,
                "return_rate": getattr(r, "return_rate", 0.0) or 0.0,
                "summary_text": r.summary_text,
                "created_at": r.created_at.strftime("%Y-%m-%d %H:%M:%S") if r.created_at else ""
            }
            for r in records
        ]
    finally:
        session.close()


def delete_history_record(history_id: int) -> bool:
    session = SessionLocal()
    try:
        record = session.query(AnalysisHistory).filter(AnalysisHistory.id == history_id).first()
        if record:
            session.delete(record)
            session.commit()
            return True
        return False
    except Exception:
        session.rollback()
        return False
    finally:
        session.close()


def record_training_run(
    model_type: str,
    architecture: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    metrics: Dict[str, Any],
    status: str = "COMPLETED"
) -> int:
    session = SessionLocal()
    try:
        run = TrainingRun(
            model_type=model_type,
            architecture=architecture,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            metrics_json=json.dumps(metrics),
            status=status
        )
        session.add(run)
        session.commit()
        return run.id
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_training_runs() -> List[Dict[str, Any]]:
    session = SessionLocal()
    try:
        runs = session.query(TrainingRun).order_by(TrainingRun.created_at.desc()).all()
        result = []
        for r in runs:
            metrics = {}
            if r.metrics_json:
                try:
                    metrics = json.loads(r.metrics_json)
                except Exception:
                    pass
            result.append({
                "id": r.id,
                "model_type": r.model_type,
                "architecture": r.architecture,
                "epochs": r.epochs,
                "batch_size": r.batch_size,
                "learning_rate": r.learning_rate,
                "metrics": metrics,
                "status": r.status,
                "created_at": r.created_at.strftime("%Y-%m-%d %H:%M:%S") if r.created_at else ""
            })
        return result
    finally:
        session.close()


def get_overall_stats() -> Dict[str, Any]:
    session = SessionLocal()
    try:
        total_products = session.query(Product).count()
        total_reviews = session.query(Review).count()
        total_predictions = session.query(AspectPrediction).count()

        pos_count = session.query(AspectPrediction).filter(AspectPrediction.sentiment == "positive").count()
        neg_count = session.query(AspectPrediction).filter(AspectPrediction.sentiment == "negative").count()
        neu_count = session.query(AspectPrediction).filter(AspectPrediction.sentiment == "neutral").count()

        returned_count = session.query(Review).filter(Review.return_status.in_(["Returned", "Exchange/Replacement"])).count()
        global_return_rate = round((returned_count / max(1, total_reviews)) * 100, 1)

        return {
            "total_products": total_products,
            "total_reviews": total_reviews,
            "total_aspects": total_predictions,
            "positive_count": pos_count,
            "negative_count": neg_count,
            "neutral_count": neu_count,
            "returned_count": returned_count,
            "global_return_rate": global_return_rate
        }
    finally:
        session.close()


# Automatically initialize DB tables on import
init_db()
