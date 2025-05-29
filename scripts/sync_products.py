from pymongo import MongoClient
import requests
from tqdm import tqdm
import chromadb
from services.chromadb_handler import ChromaDBHandler
from services.embedding import EmbeddingService
from config import get_settings

# Initialize settings
settings = get_settings()

# Shopify GraphQL query
QUERY = '''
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
}'''

async def fetch_all_products():
    """Fetch all products from Shopify."""
    headers = {
        "Content-Type": "application/json",
        "X-Shopify-Storefront-Access-Token": settings.SHOPIFY_STOREFRONT_ACCESS_TOKEN
    }

    cursor = None
    page_size = 10
    products = []

    while True:
        variables = {"cursor": cursor, "pageSize": page_size}
        response = requests.post(
            settings.SHOPIFY_STORE_URL + "/api/graphql.json",
            json={"query": QUERY, "variables": variables},
            headers=headers
        )

        data = response.json()
        if "errors" in data:
            print("❌ GraphQL Error:", data["errors"])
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

async def store_to_mongodb(products):
    """Store products in MongoDB."""
    client = MongoClient(settings.MONGODB_URI)
    db = client.ecommerce
    collection = db.products

    # Clear existing products
    product_count = await collection.count_documents({})
    if product_count > 0:
        print(f"🔄 Clearing {product_count} old products from MongoDB...")
        await collection.delete_many({})
    else:
        print("No old products found in MongoDB.")
    
    if products:
        await collection.insert_many(products)
        print(f"✅ Stored {len(products)} products into MongoDB.")
    else:
        print("⚠️ No products to insert.")

async def embed_and_store_to_chroma(products):
    """Generate embeddings and store products in ChromaDB."""
    embedding_service = EmbeddingService()
    chroma_handler = ChromaDBHandler()

    print(f"🔄 Embedding {len(products)} products into ChromaDB...")

    # Delete old embeddings
    all_ids = [str(p["product_id"]) for p in products]
    if all_ids:
        print("Deleting old embeddings from ChromaDB...")
        await chroma_handler.product_collection.delete(ids=all_ids)

    # Store new embeddings
    for product in tqdm(products):
        product_id = str(product.get("product_id"))
        # Fix metadata: remove _id and convert lists to strings
        meta = product.copy()
        if '_id' in meta:
            del meta['_id']
        for k, v in meta.items():
            if isinstance(v, list):
                meta[k] = ",".join(map(str, v))
        
        # Generate embedding
        emb = embedding_service.get_product_embedding(product)
        await chroma_handler.add_product(
            product_id=product_id,
            embedding=emb.tolist(),
            metadata=meta
        )
    
    print(f"✅ Stored {len(products)} products in ChromaDB.")

async def sync_products():
    """Synchronize products from Shopify to MongoDB and ChromaDB."""
    print("🔄 Starting product synchronization...")
    
    try:
        # Fetch products from Shopify
        products = await fetch_all_products()
        print(f"✅ Fetched {len(products)} products from Shopify")

        # Store in MongoDB
        await store_to_mongodb(products)

        # Store in ChromaDB
        await embed_and_store_to_chroma(products)

        print("✅ Product synchronization completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during synchronization: {str(e)}")
        raise

if __name__ == "__main__":
    import asyncio
    asyncio.run(sync_products())
