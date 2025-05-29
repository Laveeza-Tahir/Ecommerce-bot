from pymongo import MongoClient
# from config import get_settings 
import requests
from tqdm import tqdm
import chromadb
from services.chromadb_handler import ChromaDBHandler
from services.embedding import EmbeddingService
import asyncio

# Get settings
# settings = get_settings()

# Shopify configuration (now using settings)
SHOPIFY_GRAPHQL_URL = "https://sehal-mall.myshopify.com/api/graphql.json"
ACCESS_TOKEN = '57c0be6da47f53387fbd6d0fddfd56a5'
MONGODB_URI= "mongodb://localhost:27017"

# GraphQL query (as string)
QUERY = """
query($cursor: String, $pageSize: Int) {
    products(first: $pageSize, after: $cursor) {
        pageInfo {
            hasNextPage
            hasPreviousPage
        }
        edges {
            cursor
            node {
                id
                title
                vendor
                description
                descriptionHtml
                totalInventory
                availableForSale
                productType
                onlineStoreUrl
                collections(first: 1) {
                    pageInfo {
                        hasNextPage
                        hasPreviousPage
                    }
                    edges {
                        node {
                            id
                        }
                    }
                }
                options {
                    id
                    name
                    values
                }
                variants(first: 250) {
                    pageInfo {
                        hasNextPage
                        hasPreviousPage
                    }
                    edges {
                        node {
                            id
                            title
                            availableForSale
                            quantityAvailable
                            selectedOptions {
                                name
                                value
                            }
                            image {
                                src
                            }
                            price {
                                amount
                                currencyCode
                            }
                            compareAtPrice {
                                amount
                                currencyCode
                            }
                        }
                    }
                }
                images(first: 250) {
                    edges {
                        node {
                            src
                        }
                    }
                }
            }
        }
    }
}"""

def fetch_all_products():
    headers = {
        "Content-Type": "application/json",
        "X-Shopify-Storefront-Access-Token": ACCESS_TOKEN
    }

    cursor = None
    page_size = 10
    products = []

    while True:
        variables = {"cursor": cursor, "pageSize": page_size}
        response = requests.post(
            SHOPIFY_GRAPHQL_URL,
            json={"query": QUERY, "variables": variables},
            headers=headers
        )

        data = response.json()
        if "errors" in data:
    
            break

        edges = data["data"]["products"]["edges"]
        for edge in edges:
            node = edge["node"]

            # Extract sizes/colors
            sizes, colors = [], []
            for option in node["options"]:
                name = option["name"].lower()
                if name == "size":
                    sizes = option["values"]
                elif name == "color":
                    colors = option["values"]

            # Extract images
            images = [img["node"]["src"] for img in node["images"]["edges"]]
            main_image = images[0] if images else ""

            # Extract variants
            variants = []
            for v in node["variants"]["edges"]:
                v_node = v["node"]
                variant = {
                    "id": v_node["id"],
                    "title": v_node["title"],
                    "available": v_node["availableForSale"],
                    "quantity": v_node["quantityAvailable"],
                    "price": v_node["price"]["amount"] if v_node["price"] else None,
                    "currency": v_node["price"]["currencyCode"] if v_node["price"] else None,
                    "compare_at_price": v_node["compareAtPrice"]["amount"] if v_node["compareAtPrice"] else None,
                    "image": v_node["image"]["src"] if v_node["image"] else main_image
                }
                variants.append(variant)

            product = {
                "product_id": node["id"],
                "title": node["title"],
                "vendor": node["vendor"],
                "product_url": node["onlineStoreUrl"],
                "description": node["description"],
                "available": node["availableForSale"],
                "inventory": node["totalInventory"],
                "product_type": node["productType"],
                "sizes": sizes,
                "colors": colors,
                "images": images,
                "main_image": main_image,
                "variants": variants,
                "price": variants[0]["price"] if variants else None,
                "currency": variants[0]["currency"] if variants else None,
                "compare_at_price": variants[0]["compare_at_price"] if variants else None
            }

            products.append(product)

        if not data["data"]["products"]["pageInfo"]["hasNextPage"]:
            break
        cursor = edges[-1]["cursor"]

    return products

def store_to_mongodb(products):
    client = MongoClient(MONGODB_URI)
    db = client["ecommerce"]
    collection = db["products"]
    product_count = collection.count_documents({})
    if product_count > 0:
    
        collection.delete_many({})  # clear old products

    
    
    if products:
        collection.insert_many(products)


def embed_and_store_to_chroma(products):
    embedding_service = EmbeddingService()
    chroma_handler = ChromaDBHandler()


    # Purani embeddings delete karo (sabhi ids delete karo)
    all_ids = [str(p["product_id"]) for p in products]
    if all_ids:
    
        chroma_handler.product_collection.delete(ids=all_ids)

    
    for product in tqdm(products):
        product_id = str(product.get("product_id"))
        # Fix metadata: remove _id and convert lists to strings
        meta = product.copy()
        if '_id' in meta:
            del meta['_id']
        for k, v in meta.items():
            if isinstance(v, list):
                meta[k] = ",".join(map(str, v))
        # Generate embedding using EmbeddingService
        emb = embedding_service.get_product_embedding(product)
        asyncio.run(chroma_handler.add_product(
            product_id=product_id,
            embedding=emb.tolist(),
            metadata=meta
        ))


if __name__ == "__main__":
    products = fetch_all_products()
    store_to_mongodb(products)
    chroma_client = chromadb.Client()
    embed_and_store_to_chroma(products)