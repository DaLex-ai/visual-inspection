"""Configured product labels and routing to explicitly supported model adapters."""

import json
from typing import Literal, Annotated

from pydantic import BaseModel, ConfigDict, Field

from .config import RECIPES


class Product(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,63}$")]
    label: Annotated[str, Field(min_length=1, max_length=100)]
    adapter: Literal["bottle", "screw_bag"]


def load_products(path=None):
    defaults = [
        Product(id="bottle", label="Бутылка", adapter="bottle"),
        Product(id="screw_bag", label="Комплект деталей", adapter="screw_bag"),
    ]
    products = {p.id: p for p in defaults}
    if path:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("Product configuration must be a JSON list.")
        seen = set()
        for item in raw:
            product = Product.model_validate(item)
            if product.id in seen:
                raise ValueError("Duplicate product ID.")
            if product.id in RECIPES and product.id != product.adapter:
                raise ValueError("Built-in product adapter cannot be changed.")
            seen.add(product.id)
            products[product.id] = product
    return products
