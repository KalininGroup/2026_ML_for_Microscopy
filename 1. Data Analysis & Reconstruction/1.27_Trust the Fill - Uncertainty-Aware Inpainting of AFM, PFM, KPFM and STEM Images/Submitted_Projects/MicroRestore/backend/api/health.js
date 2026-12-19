import {endpoint} from '../utils/response.js';
import {health} from '../models/index.js';
export default endpoint({GET:async()=>Response.json({
  status:'ok', storage:await health(), geminiConfigured:Boolean(process.env.GEMINI_API_KEY?.trim())
})},{publicRead:true});
